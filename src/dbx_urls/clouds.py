import ipaddress
import json
import re
import socket
import urllib.request
from datetime import datetime, timedelta, timezone
from enum import Enum
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Callable, Tuple
from urllib.parse import urlparse

"""
Cloud IP range classification module.

This module provides functionality to classify IP addresses by their cloud provider
(AWS, GCP, Azure) and determine the region they belong to. It fetches and caches
IP range data from each cloud provider's published endpoints.
"""

CACHE_DIR = Path.home() / ".cloud_ip_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_TTL = timedelta(days=1)
CACHE_VERSION = 2

# URL for AWS IP ranges JSON file
AWS_IP_RANGES_URL = "https://ip-ranges.amazonaws.com/ip-ranges.json"

# URL for GCP IP ranges JSON file
GCP_IP_RANGES_URL = "https://www.gstatic.com/ipranges/cloud.json"

# URL for Azure download page (returns HTML containing the actual JSON download link)
AZURE_DOWNLOAD_PAGE_URL = (
    "https://www.microsoft.com/en-us/download/confirmation.aspx?id=56519"
)


class Cloud(Enum):
    """Enumeration of supported cloud providers."""

    AWS = "aws"
    GCP = "gcp"
    AZURE = "azure"
    UNKNOWN = "unknown"


@cache
def _cloud_lock(cloud: Cloud) -> Lock:
    return Lock()


@cache
def _memory_cache() -> dict[Cloud, tuple[dict, datetime]]:
    return {}


def _resolve_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    parsed = urlparse(host)
    hostname = parsed.hostname if parsed.scheme else host

    try:
        return ipaddress.ip_address(hostname)
    except ValueError:
        pass

    return ipaddress.ip_address(socket.gethostbyname(hostname))


def _is_stale(ts: datetime) -> bool:
    return datetime.now(timezone.utc) - ts > CACHE_TTL


def _file_mtime(path: Path) -> datetime | None:
    if not path.exists():
        return None
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _fetch_json(url: str) -> dict:
    """
    Fetch JSON data from the given URL.

    Args:
        url: The URL to fetch JSON from.

    Returns:
        The parsed JSON data as a dictionary.
    """
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def _fetch_azure_json() -> dict:
    """
    Fetch Azure IP ranges JSON by parsing the download page HTML.

    The Azure download page returns HTML containing a script tag with
    `window.__DLCDetails__` that holds the actual JSON file download URL.

    Returns:
        The parsed Azure IP ranges JSON data as a dictionary.

    Raises:
        ValueError: If the download URL cannot be extracted from the page.
    """
    with urllib.request.urlopen(AZURE_DOWNLOAD_PAGE_URL, timeout=30) as resp:
        html = resp.read().decode("utf-8")

    # Extract the JSON from window.__DLCDetails__={...}
    match = re.search(r"window\.__DLCDetails__\s*=\s*(\{.*?\})</script>", html)
    if not match:
        raise ValueError("Could not find __DLCDetails__ in Azure download page")

    dlc_details = json.loads(match.group(1))

    # Navigate to the download URL: dlcDetailsView.downloadFile[0].url
    download_files = dlc_details.get("dlcDetailsView", {}).get("downloadFile", [])
    if not download_files:
        raise ValueError("No downloadFile found in Azure DLCDetails")

    download_url = download_files[0].get("url")
    if not download_url:
        raise ValueError("No url found in Azure downloadFile")

    # Fetch the actual JSON file
    return _fetch_json(download_url)


def _load_or_refresh(cloud: Cloud, loader: Callable[[], dict]) -> dict:
    """
    Load cloud IP range data from cache or refresh from source.

    This function implements a three tier caching strategy:
    1. In memory cache (fastest)
    2. File system cache
    3. Remote fetch via the provided loader (slowest)

    Args:
        cloud: The cloud provider to load data for.
        loader: A callable that fetches fresh data from the remote source.

    Returns:
        The cloud IP range data as a dictionary.
    """
    mem = _memory_cache()
    path = CACHE_DIR / f"{cloud.value}_v{CACHE_VERSION}.json"

    def _mem_get() -> dict | None:
        """Check in memory cache for valid data."""
        entry = mem.get(cloud)
        if not entry:
            return None
        data, ts = entry
        if _is_stale(ts):
            return None
        return data

    def _file_get() -> dict | None:
        """Check file cache for valid data."""
        mtime = _file_mtime(path)
        if not mtime or _is_stale(mtime):
            return None
        data = json.loads(path.read_text())
        mem[cloud] = (data, mtime)
        return data

    if data := _mem_get():
        return data

    if data := _file_get():
        return data

    lock = _cloud_lock(cloud)
    with lock:
        # Double check after acquiring lock
        if data := _mem_get():
            return data

        if data := _file_get():
            return data

        # Fetch fresh data using the provided loader
        data = loader()
        with NamedTemporaryFile(delete=True) as tmp:
            tmp_path = Path(tmp.name)
            tmp_path.write_text(json.dumps(data, indent=2))
            tmp_path.rename(path)
            mtime = _file_mtime(path) or datetime.now(timezone.utc)
            mem[cloud] = (data, mtime)
            return data


def _find_aws_region(ip: ipaddress._BaseAddress) -> str | None:
    """
    Find the AWS region for the given IP address.

    Args:
        ip: The IP address to look up.

    Returns:
        The AWS region name if found, None otherwise.
    """
    data = _load_or_refresh(Cloud.AWS, loader=lambda: _fetch_json(AWS_IP_RANGES_URL))

    for p in data.get("prefixes", []):
        if ip in ipaddress.ip_network(p["ip_prefix"]):
            return p.get("region")

    for p in data.get("ipv6_prefixes", []):
        if ip in ipaddress.ip_network(p["ipv6_prefix"]):
            return p.get("region")

    return None


def _find_gcp_region(ip: ipaddress._BaseAddress) -> str | None:
    """
    Find the GCP region for the given IP address.

    Args:
        ip: The IP address to look up.

    Returns:
        The GCP region (scope) name if found, None otherwise.
    """
    data = _load_or_refresh(Cloud.GCP, loader=lambda: _fetch_json(GCP_IP_RANGES_URL))

    for p in data.get("prefixes", []):
        cidr = p.get("ipv4Prefix") or p.get("ipv6Prefix")
        if cidr and ip in ipaddress.ip_network(cidr):
            return p.get("scope")

    return None


def _find_azure_region(ip: ipaddress._BaseAddress) -> str | None:
    """
    Find the Azure region for the given IP address.

    Args:
        ip: The IP address to look up.

    Returns:
        The Azure region name if found, None otherwise.
    """
    data = _load_or_refresh(Cloud.AZURE, loader=_fetch_azure_json)

    for svc in data.get("values", []):
        region = svc.get("properties", {}).get("region")
        for prefix in svc.get("properties", {}).get("addressPrefixes", []):
            if ip in ipaddress.ip_network(prefix):
                return region

    return None


def classify(url: str) -> Tuple[Cloud, str | None]:
    """
    Classify a URL or hostname by its cloud provider and region.

    Resolves the given URL/hostname to an IP address and checks it against
    the IP ranges published by AWS, GCP, and Azure.

    Args:
        url: A URL or hostname to classify.

    Returns:
        A tuple of (Cloud, region) where Cloud is the provider enum and
        region is the region/scope string, or (Cloud.UNKNOWN, None) if
        the IP does not belong to any known cloud provider.
    """
    ip = _resolve_ip(url)

    # Check for None explicitly since region can be empty string (e.g., Azure global services)
    if (r := _find_aws_region(ip)) is not None:
        return Cloud.AWS, r

    if (r := _find_gcp_region(ip)) is not None:
        return Cloud.GCP, r

    if (r := _find_azure_region(ip)) is not None:
        return Cloud.AZURE, r

    return Cloud.UNKNOWN, None


if __name__ == "__main__":
    import sys

    cloud, region = classify(sys.argv[1])
    print(cloud.value, region)
