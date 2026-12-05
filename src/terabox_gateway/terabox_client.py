"""TeraBox API client module.

This module handles all interactions with the TeraBox API,
including fetching file information, download links, and formatting responses.
"""

import asyncio
import logging
import re
import time
from typing import Any, Dict, List, Optional, Union
from urllib.parse import parse_qs, urlparse

import aiohttp

from .config import headers, load_cookies
from .utils import find_between, extract_thumbnail_dimensions, get_formatted_size, request_with_retry


class FileList(list):
    """Subclass of list to carry additional metadata like fallback_no_cookie."""
    fallback_no_cookie: bool = False
    used_cookies: bool = False


# ── Direct Terabox fetch (no Cloudflare Worker proxy) ─────────────────────
# Vercel's egress is NOT challenged by Terabox (verified: the WAP share page
# returns HTTP 200 with an extractable jsToken from Vercel), while Cloudflare's
# datacenter IPs are served a challenge page with no jsToken. The gateway
# therefore fetches the share page and calls the Terabox list API itself.
# The worker proxy (PROXY_BASE_URL in config.py) is still used for the
# stream / segment / thumbnail / lookup modes, which need the worker's
# streaming and KV-cache behaviour.

# Candidate hosts, tried sequentially with early exit on the first success —
# same approach (and same URLs) as the worker proxy's fetchSharePage.
_DIRECT_PAGE_URLS = [
    "https://www.terabox.app/wap/share/filelist",
    "https://www.terabox.com/wap/share/filelist",
    "https://1024terabox.com/wap/share/filelist",
]
_DIRECT_LIST_URLS = [
    "https://www.terabox.com/share/list",
    "https://www.terabox.app/share/list",
]
_DIRECT_INFO_URLS = [
    "https://www.terabox.com/api/shorturlinfo",
    "https://www.terabox.app/api/shorturlinfo",
]
_DIRECT_DOWNLOAD_URLS = [
    "https://www.terabox.com/share/download",
    "https://www.terabox.app/share/download",
]

# Query params every Terabox API call carries.
_APP_PARAMS = {"app_id": "250528", "web": "1", "channel": "dubox", "clienttype": "0"}

# jsToken patterns, in priority order (same as the worker proxy).
_TOKEN_PATTERNS = [
    re.compile(r"%28%22([0-9A-Fa-f]{64,})%22%29"),        # fn("<hex>") URL-encoded (current pages)
    re.compile(r'"jsToken"\s*:\s*"([0-9A-Fa-f]{32,})"'),   # "jsToken": "<hex>"
    re.compile(r"jsToken[\"'\s:=]+([0-9A-Fa-f]{64,})"),    # jsToken = "<hex>" / jsToken: '<hex>'
]

# Overall deadline for one direct resolve (mirrors the worker's 25 s), a
# per-request timeout, and a capped retry count so a slow upstream cannot
# blow the serverless function timeout.
_DIRECT_DEADLINE_SECONDS = 25.0
_DIRECT_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=8, connect=5)
_DIRECT_MAX_RETRIES = 1


def _extract_js_token(html: str) -> Optional[str]:
    """Extract the jsToken from share-page HTML (first matching pattern wins)."""
    if not html:
        return None
    for pattern in _TOKEN_PATTERNS:
        match = pattern.search(html)
        if match:
            return match.group(1)
    return None


def _deadline_reached(deadline: float) -> bool:
    return time.monotonic() > deadline


async def _fetch_share_page_direct(
    session: aiohttp.ClientSession, surl: str, deadline: float
) -> Dict[str, Any]:
    """Fetch the Terabox share page directly and extract the jsToken.

    Tries the three candidate WAP hosts sequentially (each 302-redirects to
    /sharing/link, which aiohttp follows) and returns {"token": ..., "html": ...}
    on the first page that yields a token, or {"error": ...} if none does.
    """
    last_error = "no candidate host answered"
    for base in _DIRECT_PAGE_URLS:
        if _deadline_reached(deadline):
            break
        try:
            async with request_with_retry(
                session,
                "GET",
                base,
                params={"surl": surl},
                timeout=_DIRECT_REQUEST_TIMEOUT,
                max_retries=_DIRECT_MAX_RETRIES,
                headers={"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"},
            ) as response:
                if response.status != 200:
                    last_error = f"HTTP {response.status} from {base}"
                    continue
                html = await response.text()
        except Exception as e:
            last_error = str(e)
            continue
        token = _extract_js_token(html)
        if token:
            return {"token": token, "html": html}
        last_error = f"no jsToken in page from {base}"
    return {"error": last_error}


async def _call_share_list_direct(
    session: aiohttp.ClientSession,
    js_token: str,
    surl: str,
    dir_path: str = "/",
    order: str = "asc",
    by: str = "name",
    page: str = "1",
    num: str = "100",
    root: str = "",
    password: str = "",
    dplogid: str = "",
    deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """Call the Terabox /share/list API directly.

    Returns the raw JSON dict, or {"errno": -1, "error": ...} if no list
    host answers with usable JSON.
    """
    params = dict(_APP_PARAMS)
    params.update({
        "jsToken": js_token,
        "shorturl": surl,
        "dir": dir_path,
        "order": order,
        "by": by,
        "page": page,
        "num": num,
    })
    if root:
        params["root"] = root
    if password:
        params["pwd"] = password
    if dplogid:
        params["dplogid"] = dplogid
    last_error = "no list host answered"
    for base in _DIRECT_LIST_URLS:
        if deadline is not None and _deadline_reached(deadline):
            break
        try:
            async with request_with_retry(
                session,
                "GET",
                base,
                params=params,
                timeout=_DIRECT_REQUEST_TIMEOUT,
                max_retries=_DIRECT_MAX_RETRIES,
                headers={"Accept": "application/json"},
            ) as response:
                if response.status != 200:
                    last_error = f"HTTP {response.status} from {base}"
                    continue
                try:
                    data = await response.json()
                except Exception:
                    last_error = f"non-JSON response (HTTP {response.status}) from {base}"
                    continue
                if isinstance(data, dict):
                    return data
                last_error = f"non-dict JSON from {base}"
        except Exception as e:
            last_error = str(e)
            continue
    return {"errno": -1, "error": last_error}


async def _call_shorturl_info_direct(
    session: aiohttp.ClientSession,
    js_token: str,
    surl: str,
    deadline: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Call /api/shorturlinfo directly for sign/timestamp (dlink fill).

    Returns the raw JSON dict, or None if no info host answers.
    """
    params = dict(_APP_PARAMS)
    params.update({"jsToken": js_token, "shorturl": surl, "root": "1"})
    for base in _DIRECT_INFO_URLS:
        if deadline is not None and _deadline_reached(deadline):
            break
        try:
            async with request_with_retry(
                session,
                "GET",
                base,
                params=params,
                timeout=_DIRECT_REQUEST_TIMEOUT,
                max_retries=_DIRECT_MAX_RETRIES,
                headers={"Accept": "application/json"},
            ) as response:
                if response.status != 200:
                    continue
                data = await response.json()
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return None


async def _call_share_download_direct(
    session: aiohttp.ClientSession,
    js_token: str,
    surl: str,
    uk: str,
    shareid: str,
    fid: str,
    sign: str,
    timestamp: str,
    randsk: str = "",
    dplogid: str = "",
    deadline: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Call /share/download directly for one file's dlink (dlink fill).

    Returns the raw JSON dict, or None if no download host answers.
    """
    # Mirror the web UI call: fid_list as a JSON array string (not fid),
    # randsk from shorturlinfo (param + cookie), dplogid from the list
    # response, and the paging params the UI sends.
    params = dict(_APP_PARAMS)
    params.update({
        "jsToken": js_token,
        "shorturl": surl,
        "uk": uk,
        "shareid": shareid,
        "fid_list": f"[{fid}]",
        "sign": sign,
        "timestamp": timestamp,
        "page": "1",
        "num": "50",
        "order": "time",
        "desc": "1",
        "site": "0",
    })
    if randsk:
        params["randsk"] = randsk
        try:
            session.cookie_jar.update_cookies(
                {"randsk": randsk}, "https://www.terabox.com"
            )
        except Exception:
            pass
    if dplogid:
        params["dplogid"] = dplogid
    for base in _DIRECT_DOWNLOAD_URLS:
        if deadline is not None and _deadline_reached(deadline):
            break
        try:
            async with request_with_retry(
                session,
                "GET",
                base,
                params=params,
                timeout=_DIRECT_REQUEST_TIMEOUT,
                max_retries=_DIRECT_MAX_RETRIES,
                headers={
                    "Accept": "application/json",
                    "Referer": f"https://www.terabox.com/sharing/link?surl={surl}",
                },
            ) as response:
                if response.status != 200:
                    continue
                data = await response.json()
                if isinstance(data, dict):
                    return data
        except Exception:
            continue
    return None


async def _resolve_share_direct(
    session: aiohttp.ClientSession,
    surl: str,
    password: str,
    cookies: Dict[str, str],
    deadline: float,
    raw_surl: str = "",
) -> Dict[str, Any]:
    """Direct equivalent of the worker proxy's mode=resolve, using an
    already-open session (whose cookie jar carries the ndus cookie).

    Returns the raw Terabox list response with jsToken + dplogid merged in,
    or {"error": ..., "errno": -1} on failure.
    """
    page = await _fetch_share_page_direct(session, surl, deadline)
    if "error" in page:
        return {
            "error": f"Failed to extract jsToken across all candidate domains: {page['error']}",
            "errno": -1,
        }
    token = page["token"]

    upstream = await _call_share_list_direct(
        session, token, surl, root="1", password=password, deadline=deadline
    )
    if not isinstance(upstream, dict) or "errno" not in upstream:
        return {"error": "Terabox list API did not return JSON", "errno": -1}

    # Merge the tokens callers need for directory listings. (Python ints are
    # arbitrary precision, so request_id needs no exact-digit recovery here.)
    upstream = {
        **upstream,
        "jsToken": token,
        "dplogid": str(upstream.get("request_id") or upstream.get("request_id_string") or ""),
    }

    # dlink fill: Terabox only puts `dlink` on list items for authed requests.
    # If items lack it but we have an ndus cookie, try /share/download per
    # file (max 3) using sign/timestamp from /api/shorturlinfo.
    items = upstream.get("list") if isinstance(upstream.get("list"), list) else []
    needs_dlink = upstream.get("errno") == 0 and any(
        isinstance(f, dict) and f.get("isdir") != "1" and not f.get("dlink")
        for f in items
    )
    if needs_dlink and cookies.get("ndus"):
        info = await _call_shorturl_info_direct(session, token, raw_surl or surl, deadline)
        if info and info.get("errno") == 0 and info.get("sign") and info.get("timestamp"):
            uk = str(info.get("uk") or upstream.get("uk") or "")
            shareid = str(info.get("shareid") or upstream.get("share_id") or "")
            randsk = str(info.get("randsk") or "")
            dplogid = str(upstream.get("dplogid") or "")
            filled = 0
            for item in items:
                if filled >= 3 or _deadline_reached(deadline):
                    break
                if not isinstance(item, dict) or item.get("isdir") == "1" or item.get("dlink"):
                    continue
                dl = await _call_share_download_direct(
                    session, token, raw_surl or surl, uk, shareid,
                    str(item.get("fs_id") or ""), info["sign"], info["timestamp"],
                    randsk, dplogid, deadline,
                )
                if dl and dl.get("errno") == 0 and dl.get("dlink"):
                    item["dlink"] = dl["dlink"]
                    filled += 1
    return upstream


async def fetch_download_link(
    url: str, password: str = ""
) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
    """Fetch file information from a TeraBox share link by calling Terabox
    directly: fetch the WAP share page, extract the jsToken, then call
    /share/list (plus the shorturlinfo/download dlink-fill fallback).

    No Cloudflare Worker proxy is involved in this path — Vercel's egress
    is not challenged by Terabox, unlike Cloudflare's datacenter IPs.

    Args:
        url: TeraBox share URL
        password: Optional password for protected links

    Returns:
        Union[List[Dict[str, Any]], Dict[str, Any]]: List of files or error dict
    """
    try:
        # Extract surl from URL
        parsed_url = urlparse(url)
        if "surl=" in parsed_url.query:
            surl = parse_qs(parsed_url.query)["surl"][0]
        elif "/s/" in parsed_url.path:
            surl = parsed_url.path.split("/s/")[1].split("/")[0].split("?")[0]
        else:
            logging.error("Could not extract surl from URL")
            return {"error": "Invalid URL format", "errno": -1}

        # Remove leading "1" if present (TeraBox shortcode format).
        # Keep the raw code: /api/shorturlinfo rejects the stripped code
        # (errno 2) and only accepts the full code with its leading "1".
        raw_surl = surl
        if surl.startswith("1"):
            surl = surl[1:]

        # We will attempt with loaded cookies first, and retry without cookies if blocked by verification
        initial_cookies = load_cookies()
        attempts = [initial_cookies]
        # Only add a retry without cookies if we actually have cookies to test with initially
        if initial_cookies:
            attempts.append({})

        for idx, cookies_to_send in enumerate(attempts):
            is_last_attempt = (idx == len(attempts) - 1)
            try:
                connector = aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
                async with aiohttp.ClientSession(connector=connector, cookies=cookies_to_send, headers=headers) as session:
                    deadline = time.monotonic() + _DIRECT_DEADLINE_SECONDS
                    logging.info(f"Resolving share directly from Terabox (attempt={idx + 1}): surl={surl}")

                    upstream = await _resolve_share_direct(session, surl, password, cookies_to_send, deadline, raw_surl)

                    # Resolve-level failure (token extraction / non-JSON list)
                    if "error" in upstream and "list" not in upstream:
                        error_msg = upstream.get("error", "Unknown error")
                        logging.error(f"Direct resolve error: {error_msg}")

                        # Check if this is a token extraction failure (may need cookies)
                        if "jsToken" in error_msg:
                            return {
                                "error": error_msg,
                                "errno": -1,
                                "message": "Failed to extract authentication tokens. Cookies may be required for this share.",
                            }

                        return {
                            "error": error_msg,
                            "errno": -1,
                        }

                    # Handle TeraBox API errors
                    errno = upstream.get("errno", -1)
                    logging.info(f"Response errno: {errno}")

                    # Handle verification required
                    if errno == 400141 or errno == 4000020:
                        if not is_last_attempt:
                            logging.warning(f"Upstream returned errno {errno} with cookies. Retrying without cookies.")
                            continue

                        logging.warning("Link requires verification")
                        return {
                            "error": "Verification required",
                            "errno": errno,
                            "message": "This link requires password or captcha verification",
                            "surl": surl,
                            "requires_password": True,
                        }

                    # Handle other errors
                    if errno != 0:
                        error_msg = upstream.get("errmsg", "Unknown error")
                        logging.error(f"API error {errno}: {error_msg}")
                        return {"error": error_msg, "errno": errno}

                    # Check if we got the file list
                    if "list" not in upstream:
                        logging.error(f"No file list in response. Response keys: {list(upstream.keys())}")
                        return {"error": "No files found in response", "errno": -1}

                    files = upstream["list"]
                    logging.info(f"Found {len(files)} items")

                    # If it's a directory, fetch its contents directly
                    if files and files[0].get("isdir") == "1":
                        logging.info("Fetching directory contents")

                        # Extract necessary tokens from the initial response
                        js_token = upstream.get("jsToken")
                        log_id = upstream.get("dplogid")

                        if not js_token:
                            logging.warning("No jsToken in response for directory listing, returning folder info only")
                            result_files = FileList(files)
                            result_files.fallback_no_cookie = (idx > 0)
                            result_files.used_cookies = (idx == 0 and bool(cookies_to_send))
                            return result_files

                        dir_data = await _call_share_list_direct(
                            session, js_token, surl,
                            dir_path=files[0]["path"], order="asc", by="name",
                            password=password, dplogid=log_id or "",
                            deadline=deadline,
                        )
                        if isinstance(dir_data, dict) and "list" in dir_data and dir_data.get("errno") == 0:
                            files = dir_data["list"]
                            logging.info(f"Found {len(files)} files in directory")
                        else:
                            logging.warning("Failed to fetch directory contents, returning folder info")

                    result_files = FileList(files)
                    result_files.fallback_no_cookie = (idx > 0)
                    result_files.used_cookies = (idx == 0 and bool(cookies_to_send))
                    return result_files
            except Exception as e:
                logging.error(f"Error on attempt {idx + 1}: {e}", exc_info=True)
                if is_last_attempt:
                    return {"error": str(e), "errno": -1}

    except Exception as e:
        logging.error(f"Unexpected error: {e}", exc_info=True)
        return {"error": str(e), "errno": -1}


async def resolve_share_direct(
    surl: str, password: str = "", cookies: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """Resolve a share directly from Terabox (no worker proxy).

    Returns {"source": "live", "upstream": {...}} — the same shape the worker
    proxy's mode=resolve used to return — or an error dict. Used by
    /api?mode=resolve.
    """
    if cookies is None:
        cookies = load_cookies()
    raw_surl = surl
    if surl.startswith("1"):
        surl = surl[1:]

    attempts = [cookies]
    if cookies:
        attempts.append({})

    for idx, cookies_to_send in enumerate(attempts):
        is_last_attempt = idx == len(attempts) - 1
        try:
            connector = aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
            async with aiohttp.ClientSession(connector=connector, cookies=cookies_to_send, headers=headers) as session:
                deadline = time.monotonic() + _DIRECT_DEADLINE_SECONDS
                upstream = await _resolve_share_direct(session, surl, password, cookies_to_send, deadline, raw_surl)

                if "error" in upstream and "list" not in upstream:
                    return upstream

                errno = upstream.get("errno", -1)
                if errno == 400141 or errno == 4000020:
                    if not is_last_attempt:
                        logging.warning(f"Upstream returned errno {errno} with cookies. Retrying without cookies.")
                        continue
                    logging.warning("Link requires verification")
                    return {
                        "error": "Verification required",
                        "errno": errno,
                        "message": "This link requires password or captcha verification",
                        "surl": surl,
                        "requires_password": True,
                    }
                return {"source": "live", "upstream": upstream}
        except Exception as e:
            logging.error(f"Error on direct resolve attempt {idx + 1}: {e}", exc_info=True)
            if is_last_attempt:
                return {"error": str(e), "errno": -1}
    return {"error": "Verification required", "errno": 4000020}


async def fetch_share_page_html(
    surl: str, cookies: Optional[Dict[str, str]] = None
) -> Dict[str, Any]:
    """Fetch a share page's raw HTML directly (for /api?mode=page).

    Returns {"html": ...} on success, or {"error": ...} if no candidate
    host yields a page with a jsToken.
    """
    if cookies is None:
        cookies = load_cookies()
    if surl.startswith("1"):
        surl = surl[1:]
    try:
        connector = aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
        async with aiohttp.ClientSession(connector=connector, cookies=cookies, headers=headers) as session:
            deadline = time.monotonic() + _DIRECT_DEADLINE_SECONDS
            page = await _fetch_share_page_direct(session, surl, deadline)
            if "error" in page:
                return {"error": page["error"]}
            return {"html": page["html"]}
    except Exception as e:
        logging.error(f"Error fetching share page: {e}", exc_info=True)
        return {"error": str(e)}


async def call_share_list_api(
    js_token: str,
    shorturl: str,
    dir_path: str = "/",
    order: str = "asc",
    by: str = "name",
    page: str = "1",
    num: str = "100",
    root: str = "",
    password: str = "",
    dplogid: str = "",
    cookies: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Call /share/list directly with a known jsToken (for /api?mode=api).

    Returns the raw Terabox JSON dict.
    """
    if cookies is None:
        cookies = load_cookies()
    if shorturl.startswith("1"):
        shorturl = shorturl[1:]
    try:
        connector = aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
        async with aiohttp.ClientSession(connector=connector, cookies=cookies, headers=headers) as session:
            deadline = time.monotonic() + _DIRECT_DEADLINE_SECONDS
            return await _call_share_list_direct(
                session, js_token, shorturl, dir_path=dir_path, order=order,
                by=by, page=page, num=num, root=root, password=password,
                dplogid=dplogid, deadline=deadline,
            )
    except Exception as e:
        logging.error(f"Error calling share list API: {e}", exc_info=True)
        return {"errno": -1, "error": str(e)}


async def format_file_info(file_data: Dict[str, Any]) -> Dict[str, Any]:
    """Format file information for API response.

    Args:
        file_data: Raw file data from TeraBox API

    Returns:
        Dict[str, Any]: Formatted file information
    """
    thumbnails = {}
    if "thumbs" in file_data:
        for key, url in file_data["thumbs"].items():
            if url:
                dimensions = extract_thumbnail_dimensions(url)
                thumbnails[dimensions] = url

    return {
        "filename": file_data.get("server_filename", "Unknown"),
        "size": get_formatted_size(file_data.get("size", 0)),
        "size_bytes": file_data.get("size", 0),
        "download_link": file_data.get("dlink", ""),
        "is_directory": file_data.get("isdir") == "1",
        "thumbnails": thumbnails,
        "path": file_data.get("path", ""),
        "fs_id": file_data.get("fs_id", ""),
    }


async def fetch_direct_links(
    url: str, password: str = "", files: Optional[List[Dict[str, Any]]] = None
) -> Union[List[Dict[str, Any]], Dict[str, Any]]:
    """Fetch files with direct download links (alternative method).

    Args:
        url: TeraBox share URL
        password: Optional password for protected links
        files: Optional list of files already fetched from cache or API

    Returns:
        Union[List[Dict[str, Any]], Dict[str, Any]]: List of files with direct links or error dict
    """

    try:
        if files is None:
            files = await fetch_download_link(url, password)

        if isinstance(files, dict) and "error" in files:
            return files

        # Load cookies for the session (previous code referenced undefined `cookies`)
        session_cookies = load_cookies()

        connector = aiohttp.TCPConnector(resolver=aiohttp.ThreadedResolver())
        async with aiohttp.ClientSession(
            connector=connector,
            cookies=session_cookies,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=30, connect=10),
        ) as session:
            results = FileList()
            if hasattr(files, "fallback_no_cookie"):
                results.fallback_no_cookie = files.fallback_no_cookie
            if hasattr(files, "used_cookies"):
                results.used_cookies = files.used_cookies
            for item in files or []:
                # Ensure each item is a dict; skip otherwise

                if not isinstance(item, dict):
                    logging.warning(f"Skipping non-dict item in files: {type(item)}")

                    continue

                # Get direct link by following redirect

                dlink = item.get("dlink") or ""
                logging.info(f"Direct link: {dlink}")

                direct_link = None

                if dlink:
                    try:
                        async with request_with_retry(
                            session, "HEAD", dlink, allow_redirects=False
                        ) as response:
                            direct_link = response.headers.get("Location")

                    except Exception as e:
                        logging.error(f"Error getting direct link: {e}")

                results.append(
                    {
                        "filename": item.get("server_filename", "Unknown"),
                        "size": get_formatted_size(item.get("size", 0)),
                        "size_bytes": item.get("size", 0),
                        "link": dlink,
                        "direct_link": direct_link,
                        "thumbnail": (item.get("thumbs") or {}).get("url3", ""),
                    }
                )

            return results

    except Exception as e:
        logging.error(f"Error in fetch_direct_links: {e}")

        return {"error": str(e), "errno": -1}


async def _gather_format_file_info(files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Helper to run format_file_info concurrently for a list of file dicts.

    Args:
        files: List of file data dictionaries

    Returns:
        List[Dict[str, Any]]: List of formatted file information
    """
    tasks = [format_file_info(item) for item in files if isinstance(item, dict)]
    if not tasks:
        return []
    results = await asyncio.gather(*tasks)
    return results


async def _normalize_api2_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize items returned by fetch_direct_links to the /api response shape.

    Args:
        items: List of items from fetch_direct_links

    Returns:
        List[Dict[str, Any]]: Normalized list of file information
    """
    out = FileList()
    if hasattr(items, "fallback_no_cookie"):
        out.fallback_no_cookie = items.fallback_no_cookie
    if hasattr(items, "used_cookies"):
        out.used_cookies = items.used_cookies
    for item in items or []:
        try:
            if not isinstance(item, dict):
                continue
            filenamestr = item.get("filename") or item.get("server_filename", "Unknown")
            size_h = (
                item.get("size")
                if isinstance(item.get("size"), str)
                else get_formatted_size(item.get("size", 0))
            )
            size_b = item.get("size_bytes", item.get("size", 0))
            download = (
                item.get("direct_link")
                or item.get("download_link")
                or item.get("link")
                or item.get("dlink")
                or ""
            )
            thumbs: Dict[str, str] = {}
            thumb_single = item.get("thumbnail") or (item.get("thumbs") or {}).get("url3")
            if thumb_single:
                thumbs["original"] = thumb_single
            formatted = {
                "filename": filenamestr,
                "size": size_h,
                "size_bytes": size_b,
                "download_link": download,
                "is_directory": item.get("is_directory", False),
                "thumbnails": thumbs,
                "path": item.get("path", ""),
                "fs_id": item.get("fs_id", ""),
            }
            if item.get("direct_link"):
                formatted["direct_link"] = item["direct_link"]
            out.append(formatted)
        except Exception:
            continue
    return out
