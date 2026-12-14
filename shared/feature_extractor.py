"""Deterministic offline URL normalization and lexical/structural feature extraction.

This module is the single source of truth for tabular features used by both
``ml_pipeline`` (training/evaluation) and ``backend`` (real-time inference),
preventing train/serve skew and avoiding synchronous network calls.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import tldextract

from shared.exceptions import FeatureExtractionError, InvalidURLError

MAX_URL_LENGTH: int = 4096

FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "host_length",
    "domain_length",
    "subdomain_length",
    "path_length",
    "query_length",
    "fragment_length",
    "tld_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_question_marks",
    "num_equals",
    "num_ampersands",
    "num_at_symbols",
    "num_percent_encoded",
    "num_digits",
    "digit_ratio",
    "letter_ratio",
    "special_char_ratio",
    "host_digit_ratio",
    "host_hyphen_count",
    "num_subdomains",
    "path_depth",
    "query_param_count",
    "is_https",
    "has_non_standard_port",
    "has_ip_address",
    "is_punycode",
    "has_double_slash_in_path",
    "is_url_shortener",
    "is_suspicious_tld",
    "url_entropy",
    "host_entropy",
    "path_entropy",
    "suspicious_keyword_count",
    "brand_impersonation_flag",
    "max_token_length",
    "vowel_consonant_ratio",
)

_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_NON_HTTP_SCHEME_RE = re.compile(
    r"^(?:javascript|data|vbscript|file|about|chrome|edge|mailto|ftp|ftps|tel|sms):",
    re.IGNORECASE,
)
_PERCENT_ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
_HEX_IP_RE = re.compile(r"^(?:0x[0-9a-fA-F]+\.){3}0x[0-9a-fA-F]+$|^0x[0-9a-fA-F]{8}$")
_DECIMAL_IP_RE = re.compile(r"^\d{8,10}$")
_TOKEN_SPLIT_RE = re.compile(r"[/.\-_?=&:%+#~@;,:\[\]]+")

_URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "adf.ly",
        "bit.do",
        "mcaf.ee",
        "su.pr",
        "rebrand.ly",
        "shorturl.at",
        "cutt.ly",
        "tiny.cc",
        "rb.gy",
        "s.id",
        "v.gd",
        "x.co",
        "lnkd.in",
    }
)

_SUSPICIOUS_TLDS: frozenset[str] = frozenset(
    {
        "xyz",
        "top",
        "club",
        "work",
        "click",
        "link",
        "gq",
        "ml",
        "ga",
        "cf",
        "tk",
        "buzz",
        "info",
        "icu",
        "online",
        "site",
        "website",
        "space",
        "live",
        "support",
        "shop",
        "cyou",
        "cfd",
        "sbs",
        "rest",
        "pw",
        "cc",
        "zip",
        "mov",
    }
)

_SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "login",
    "signin",
    "sign-in",
    "verify",
    "verification",
    "secure",
    "security",
    "update",
    "confirm",
    "account",
    "banking",
    "bank",
    "wallet",
    "password",
    "credential",
    "webscr",
    "cmd",
    "dispatch",
    "unlock",
    "suspend",
    "limited",
    "recover",
    "billing",
    "invoice",
    "auth",
    "sso",
    "otp",
)

_KNOWN_BRANDS: tuple[str, ...] = (
    "paypal",
    "apple",
    "icloud",
    "microsoft",
    "office365",
    "outlook",
    "onedrive",
    "google",
    "gmail",
    "facebook",
    "instagram",
    "whatsapp",
    "netflix",
    "amazon",
    "ebay",
    "chase",
    "wellsfargo",
    "bankofamerica",
    "citibank",
    "hsbc",
    "coinbase",
    "binance",
    "metamask",
    "blockchain",
    "dropbox",
    "adobe",
    "dhl",
    "fedex",
    "usps",
    "steam",
    "roblox",
    "tiktok",
    "linkedin",
)

_VOWELS: frozenset[str] = frozenset("aeiou")
_CONSONANTS: frozenset[str] = frozenset("bcdfghjklmnpqrstvwxyz")

# Completely offline PSL extractor (no remote suffix list fetches, no disk cache)
_OFFLINE_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


def _is_ip_host(hostname: str) -> bool:
    """Return True if hostname is an IPv4, IPv6, hex IP, or 32-bit decimal IP."""
    cleaned = hostname.strip("[]")
    try:
        ipaddress.ip_address(cleaned)
        return True
    except ValueError:
        pass
    if _HEX_IP_RE.match(cleaned):
        return True
    if _DECIMAL_IP_RE.match(cleaned):
        try:
            val = int(cleaned)
            return 0 <= val <= 0xFFFFFFFF
        except ValueError:
            return False
    return False


def _shannon_entropy(text: str) -> float:
    """Compute base-2 Shannon entropy for a string."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    entropy = 0.0
    for count in counts.values():
        prob = count / length
        entropy -= prob * math.log2(prob)
    return entropy


def normalize_url(raw_url: str) -> str:
    """Validate and normalize a raw URL string deterministically.

    Args:
        raw_url: Input URL or bare domain string.

    Returns:
        Normalized URL with lowercase scheme and hostname.

    Raises:
        InvalidURLError: If the input is empty, contains whitespace/control chars,
            exceeds ``MAX_URL_LENGTH``, uses a non-HTTP(S) scheme, or has an invalid host.
    """
    if not isinstance(raw_url, str):
        raise InvalidURLError("URL must be a string.")

    stripped = raw_url.strip()
    if not stripped:
        raise InvalidURLError("URL cannot be empty.")

    if len(stripped) > MAX_URL_LENGTH:
        raise InvalidURLError(
            f"URL exceeds maximum allowed length of {MAX_URL_LENGTH} characters."
        )

    for ch in stripped:
        code_point = ord(ch)
        if code_point < 32 or code_point == 127 or ch.isspace():
            raise InvalidURLError("URL contains invalid whitespace or control characters.")

    if _NON_HTTP_SCHEME_RE.match(stripped):
        raise InvalidURLError("Only HTTP and HTTPS URLs are supported.")

    candidate = stripped if _SCHEME_PREFIX_RE.match(stripped) else f"http://{stripped}"

    try:
        parsed = urlsplit(candidate)
    except ValueError as exc:
        raise InvalidURLError(f"Malformed URL syntax: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise InvalidURLError(f"Unsupported URL scheme: '{scheme}'.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise InvalidURLError(f"Invalid port in URL: {exc}") from exc

    hostname = parsed.hostname
    if not hostname:
        raise InvalidURLError("URL must contain a valid hostname.")

    hostname = hostname.lower().rstrip(".")
    if not hostname:
        raise InvalidURLError("URL hostname cannot be empty.")

    is_ip = _is_ip_host(hostname)
    if (
        not is_ip
        and hostname != "localhost"
        and ("." not in hostname or ".." in hostname or hostname.startswith("."))
    ):
        raise InvalidURLError(f"Invalid domain hostname: '{hostname}'.")

    host_part = f"[{hostname}]" if ":" in hostname else hostname
    netloc = f"{host_part}:{port}" if port is not None else host_part
    if parsed.username:
        userinfo = parsed.username
        if parsed.password is not None:
            userinfo = f"{userinfo}:{parsed.password}"
        netloc = f"{userinfo}@{netloc}"

    path = parsed.path or ""
    normalized = f"{scheme}://{netloc}{path}"
    if parsed.query:
        normalized = f"{normalized}?{parsed.query}"
    if parsed.fragment:
        normalized = f"{normalized}#{parsed.fragment}"
    return normalized


def extract_registrable_domain(url: str) -> str:
    """Extract offline eTLD+1 registrable domain (or IP host) for grouped splitting."""
    normalized = normalize_url(url)
    parsed = urlsplit(normalized)
    hostname = (parsed.hostname or "").lower()
    if _is_ip_host(hostname) or hostname == "localhost":
        return hostname
    extracted = _OFFLINE_TLD_EXTRACTOR(hostname)
    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}".lower()
    return hostname


class URLFeatureExtractor:
    """Deterministic offline extractor producing a fixed 40-feature vector for URLs."""

    feature_names: tuple[str, ...]

    def __init__(self) -> None:
        self.feature_names = FEATURE_NAMES

    def get_feature_names(self) -> list[str]:
        """Return ordered feature names matching ``extract_vector`` output."""
        return list(self.feature_names)

    def extract_registrable_domain(self, url: str) -> str:
        """Return eTLD+1 registrable domain using offline PSL snapshot."""
        return extract_registrable_domain(url)

    def extract_dict(self, url: str) -> dict[str, float]:
        """Extract all 40 lexical and structural features as a float dictionary.

        Raises:
            InvalidURLError: If the URL fails validation/normalization.
            FeatureExtractionError: If unexpected computation failure occurs.
        """
        normalized = normalize_url(url)
        try:
            parsed = urlsplit(normalized)
            hostname = (parsed.hostname or "").lower()
            path = parsed.path or ""
            query = parsed.query or ""
            fragment = parsed.fragment or ""
            port = parsed.port

            is_ip = _is_ip_host(hostname)
            if is_ip:
                domain_name = ""
                subdomain = ""
                suffix = ""
                registrable = hostname
            else:
                ext = _OFFLINE_TLD_EXTRACTOR(hostname)
                domain_name = ext.domain.lower()
                subdomain = ext.subdomain.lower()
                suffix = ext.suffix.lower()
                registrable = (
                    f"{domain_name}.{suffix}" if domain_name and suffix else hostname
                )

            url_len = len(normalized)
            host_len = len(hostname)
            domain_len = len(domain_name)
            subdomain_len = len(subdomain)
            path_len = len(path)
            query_len = len(query)
            fragment_len = len(fragment)
            tld_len = len(suffix)

            num_dots = float(normalized.count("."))
            num_hyphens = float(normalized.count("-"))
            num_underscores = float(normalized.count("_"))
            num_slashes = float(normalized.count("/"))
            num_qmarks = float(normalized.count("?"))
            num_equals = float(normalized.count("="))
            num_amps = float(normalized.count("&"))
            num_at = float(normalized.count("@"))
            num_pct = float(len(_PERCENT_ENCODED_RE.findall(normalized)))

            num_digits = sum(1 for ch in normalized if ch.isdigit())
            num_letters = sum(1 for ch in normalized if ch.isalpha())
            num_special = url_len - num_digits - num_letters

            digit_ratio = num_digits / max(url_len, 1)
            letter_ratio = num_letters / max(url_len, 1)
            special_char_ratio = num_special / max(url_len, 1)

            host_digits = sum(1 for ch in hostname if ch.isdigit())
            host_digit_ratio = host_digits / max(host_len, 1)
            host_hyphen_count = float(hostname.count("-"))

            num_subdomains = float(
                len([part for part in subdomain.split(".") if part]) if subdomain else 0
            )
            path_segments = [seg for seg in path.split("/") if seg]
            path_depth = float(len(path_segments))
            query_param_count = float(len(parse_qs(query, keep_blank_values=True)))

            is_https = 1.0 if parsed.scheme == "https" else 0.0
            has_non_standard_port = (
                1.0
                if (
                    port is not None
                    and not (
                        (parsed.scheme == "http" and port == 80)
                        or (parsed.scheme == "https" and port == 443)
                    )
                )
                else 0.0
            )
            has_ip_address = 1.0 if is_ip else 0.0
            is_punycode = 1.0 if "xn--" in hostname else 0.0
            has_double_slash_in_path = 1.0 if "//" in path else 0.0
            is_url_shortener = 1.0 if registrable in _URL_SHORTENERS else 0.0
            top_tld = suffix.split(".")[-1] if suffix else ""
            is_suspicious_tld = 1.0 if top_tld in _SUSPICIOUS_TLDS else 0.0

            url_entropy = _shannon_entropy(normalized)
            host_entropy = _shannon_entropy(hostname)
            path_entropy = _shannon_entropy(path)

            lower_url = normalized.lower()
            suspicious_keyword_count = float(
                sum(1 for kw in _SUSPICIOUS_KEYWORDS if kw in lower_url)
            )

            non_domain_text = f"{subdomain}/{path}?{query}".lower()
            brand_impersonation = 0.0
            for brand in _KNOWN_BRANDS:
                # Case 1: brand appears in subdomain/path/query for a different domain
                if brand in non_domain_text and brand not in domain_name:
                    brand_impersonation = 1.0
                    break
                # Case 2: brand appears inside a composite domain name like paypal-verify.xyz
                if brand in domain_name and domain_name != brand:
                    brand_impersonation = 1.0
                    break

            tokens = [tok for tok in _TOKEN_SPLIT_RE.split(f"{hostname}{path}{query}") if tok]
            max_token_length = float(max((len(tok) for tok in tokens), default=0))

            lower_host = hostname.lower()
            vowels = sum(1 for ch in lower_host if ch in _VOWELS)
            consonants = sum(1 for ch in lower_host if ch in _CONSONANTS)
            vowel_consonant_ratio = vowels / max(consonants, 1)

            return {
                "url_length": float(url_len),
                "host_length": float(host_len),
                "domain_length": float(domain_len),
                "subdomain_length": float(subdomain_len),
                "path_length": float(path_len),
                "query_length": float(query_len),
                "fragment_length": float(fragment_len),
                "tld_length": float(tld_len),
                "num_dots": num_dots,
                "num_hyphens": num_hyphens,
                "num_underscores": num_underscores,
                "num_slashes": num_slashes,
                "num_question_marks": num_qmarks,
                "num_equals": num_equals,
                "num_ampersands": num_amps,
                "num_at_symbols": num_at,
                "num_percent_encoded": num_pct,
                "num_digits": float(num_digits),
                "digit_ratio": float(digit_ratio),
                "letter_ratio": float(letter_ratio),
                "special_char_ratio": float(special_char_ratio),
                "host_digit_ratio": float(host_digit_ratio),
                "host_hyphen_count": host_hyphen_count,
                "num_subdomains": num_subdomains,
                "path_depth": path_depth,
                "query_param_count": query_param_count,
                "is_https": is_https,
                "has_non_standard_port": has_non_standard_port,
                "has_ip_address": has_ip_address,
                "is_punycode": is_punycode,
                "has_double_slash_in_path": has_double_slash_in_path,
                "is_url_shortener": is_url_shortener,
                "is_suspicious_tld": is_suspicious_tld,
                "url_entropy": float(url_entropy),
                "host_entropy": float(host_entropy),
                "path_entropy": float(path_entropy),
                "suspicious_keyword_count": suspicious_keyword_count,
                "brand_impersonation_flag": brand_impersonation,
                "max_token_length": max_token_length,
                "vowel_consonant_ratio": float(vowel_consonant_ratio),
            }
        except InvalidURLError:
            raise
        except Exception as exc:
            raise FeatureExtractionError(
                f"Failed to extract features for URL '{normalized}': {exc}"
            ) from exc

    def extract_vector(self, url: str) -> np.ndarray:
        """Extract features as a 1D float32 numpy array in canonical feature order."""
        feature_map = self.extract_dict(url)
        return np.array(
            [feature_map[name] for name in self.feature_names],
            dtype=np.float32,
        )

    def extract_batch(
        self,
        urls: Sequence[str],
        *,
        skip_invalid: bool = False,
    ) -> pd.DataFrame:
        """Extract features for a sequence of URLs as a typed pandas DataFrame."""
        rows: list[dict[str, float]] = []
        for url in urls:
            try:
                rows.append(self.extract_dict(url))
            except InvalidURLError:
                if skip_invalid:
                    continue
                raise
        if not rows:
            return pd.DataFrame(columns=list(self.feature_names), dtype=np.float32)
        df = pd.DataFrame(rows, columns=list(self.feature_names))
        return df.astype(np.float32)

    def explain_signals(self, features: Mapping[str, float]) -> list[str]:
        """Generate human-readable Vietnamese risk indicators from extracted features."""
        signals: list[str] = []
        if features.get("has_ip_address", 0.0) >= 1.0:
            signals.append("URL sử dụng địa chỉ IP trực tiếp thay vì tên miền")
        if features.get("brand_impersonation_flag", 0.0) >= 1.0:
            signals.append(
                "Phát hiện dấu hiệu giả mạo thương hiệu trong tên miền phụ hoặc đường dẫn"
            )
        if features.get("is_punycode", 0.0) >= 1.0:
            signals.append("Tên miền sử dụng mã hóa Punycode (IDN) dễ gây nhầm lẫn ký tự")
        if features.get("num_at_symbols", 0.0) >= 1.0:
            signals.append("URL chứa ký tự '@' có thể dùng để che giấu tên miền đích")
        if features.get("is_suspicious_tld", 0.0) >= 1.0:
            signals.append("Sử dụng TLD thường xuất hiện trong các chiến dịch phishing")
        if features.get("is_url_shortener", 0.0) >= 1.0:
            signals.append("URL sử dụng dịch vụ rút gọn liên kết che giấu đích đến")
        if features.get("has_non_standard_port", 0.0) >= 1.0:
            signals.append("Kết nối qua cổng mạng không tiêu chuẩn")
        if features.get("suspicious_keyword_count", 0.0) >= 2.0:
            signals.append("Chứa nhiều từ khóa nhạy cảm (login, verify, secure, bank...)")
        if features.get("num_subdomains", 0.0) >= 3.0:
            signals.append("Cấu trúc nhiều tầng tên miền phụ bất thường")
        if features.get("url_length", 0.0) >= 90.0:
            signals.append("Độ dài URL dài bất thường")
        if features.get("url_entropy", 0.0) >= 4.3:
            signals.append("Độ ngẫu nhiên (entropy) của chuỗi URL cao")
        if features.get("is_https", 1.0) == 0.0:
            signals.append("Trang web không sử dụng giao thức mã hóa HTTPS")
        return signals
