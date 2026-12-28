# -*- coding: utf-8 -*-
"""客户端 HTTPS 证书管理。

优先向云端 PKI 申请由云端 Root CA 签发的服务器证书：使用方（手机/电脑）安装一次根证书
后访问设备 HTTPS 即不再报警告；设备换 IP 时用同一 Root CA 重签，无需重新安装。
云端未配置或暂时不可达时，回退为本地自签名证书（沿用原有行为）。

相关环境变量（也可写入仓库目录下同名文件，逗号/换行分隔）：
- CLOUD_URL / CLOUD_TOKEN：与云端同步配置一致（start.sh 会导出 CLOUD_URL）
- CCTV_PUBLIC_IPS（文件 .cctv_public_ips）：额外写进证书 SAN 的公网 IP，如 203.0.113.5
- CCTV_CERT_HOSTS（文件 .cctv_cert_hosts）：额外写进证书 SAN 的域名（需在云端
  PKI_ALLOWED_DOMAINS 白名单内），方便用域名或 DDNS 访问设备
- CCTV_CERT_DAYS：本地自签回退证书有效期（默认 365 天）
"""
from __future__ import annotations

import datetime as dt
import ipaddress
import logging
import os
import re
import socket
from pathlib import Path

import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

log = logging.getLogger(__name__)

RENEW_BEFORE_DAYS = 30
SIGN_TIMEOUT = (3.0, 8.0)
CLOUD_INFO_TIMEOUT = (2.0, 4.0)
MAX_SANS = 30


def _not_before(cert: x509.Certificate) -> dt.datetime:
    v = getattr(cert, "not_valid_before_utc", None)
    return v if v is not None else cert.not_valid_before.replace(tzinfo=dt.timezone.utc)


def _not_after(cert: x509.Certificate) -> dt.datetime:
    v = getattr(cert, "not_valid_after_utc", None)
    return v if v is not None else cert.not_valid_after.replace(tzinfo=dt.timezone.utc)


def _load_cert(path: Path) -> x509.Certificate | None:
    if not path.is_file():
        return None
    try:
        return x509.load_pem_x509_certificate(path.read_bytes())
    except Exception:
        return None


def _key_matches(cert: x509.Certificate, key: rsa.RSAPrivateKey) -> bool:
    try:
        return cert.public_key().public_numbers() == key.public_key().public_numbers()
    except Exception:
        return False


def _cert_sans(cert: x509.Certificate) -> tuple[set[str], set[str]]:
    try:
        ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return set(), set()
    dns = {n.lower().rstrip(".") for n in ext.get_values_for_type(x509.DNSName)}
    ips = {str(ip) for ip in ext.get_values_for_type(x509.IPAddress)}
    return dns, ips


def _covers(cert: x509.Certificate, dns: list[str], ips: list[str]) -> bool:
    have_dns, have_ips = _cert_sans(cert)
    return ({n.lower().rstrip(".") for n in dns} <= have_dns
            and {str(ip) for ip in ips} <= have_ips)


def _valid_at_least(cert: x509.Certificate, days: int) -> bool:
    now = dt.datetime.now(dt.timezone.utc)
    return _not_before(cert) <= now and _not_after(cert) >= now + dt.timedelta(days=days)


def _signed_by(leaf: x509.Certificate, ca: x509.Certificate) -> bool:
    try:
        if leaf.issuer != ca.subject:
            return False
        pub = ca.public_key()
        if not isinstance(pub, rsa.RSAPublicKey):
            return False
        pub.verify(leaf.signature, leaf.tbs_certificate_bytes,
                   padding.PKCS1v15(), leaf.signature_hash_algorithm)
        return True
    except Exception:
        return False


def _read_list(env_name: str, file_name: str, base_dir: Path) -> list[str]:
    raw = os.getenv(env_name, "")
    path = base_dir / file_name
    if path.is_file():
        try:
            raw = raw + "\n" + path.read_text(encoding="utf-8")
        except OSError:
            pass
    return [v for v in re.split(r"[\s,]+", raw or "") if v]


def _device_id() -> str:
    return (os.getenv("CLOUD_DEVICE_ID") or "").strip() or socket.gethostname()


def _cloud_url(base_dir: Path) -> str:
    url = (os.getenv("CLOUD_URL") or "").strip()
    if not url:
        f = base_dir / ".cctv_cloud"
        try:
            if f.is_file():
                url = f.read_text(encoding="utf-8").strip()
        except OSError:
            url = ""
    return url.rstrip("/")


def _cloud_token() -> str:
    return (os.getenv("CLOUD_TOKEN") or "").strip()


def desired_sans(lan_ips: list[str], base_dir: Path) -> tuple[list[str], list[str]]:
    """证书 SAN：localhost、单标签主机名、局域网 IP、配置的公网 IP 和域名。"""
    dns = ["localhost"]
    try:
        hname = socket.gethostname().strip().lower()
    except Exception:
        hname = ""
    if hname and "." not in hname and hname != "localhost":
        dns.append(hname)
    for name in _read_list("CCTV_CERT_HOSTS", ".cctv_cert_hosts", base_dir):
        n = name.strip().lower().rstrip(".")
        if n and n not in dns:
            dns.append(n)
    ips: list[str] = ["127.0.0.1"]
    for raw in list(lan_ips) + _read_list("CCTV_PUBLIC_IPS", ".cctv_public_ips", base_dir):
        try:
            ip = str(ipaddress.ip_address(raw.strip()))
        except ValueError:
            continue
        if ip not in ips:
            ips.append(ip)
    return dns[:MAX_SANS], ips[:MAX_SANS]


def _load_or_create_key(key_path: Path) -> rsa.RSAPrivateKey:
    if key_path.is_file():
        try:
            key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
            if isinstance(key, rsa.RSAPrivateKey):
                return key
            log.warning("现有 HTTPS 私钥类型不支持，重新生成")
        except Exception as exc:
            log.warning("读取 HTTPS 私钥失败，重新生成: %s", exc)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = key_path.with_name(key_path.name + ".tmp")
    tmp.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, key_path)
    return key


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="ascii")
    os.replace(tmp, path)


def _build_csr(key: rsa.RSAPrivateKey, dns: list[str], ips: list[str]) -> str:
    sans = [x509.DNSName(n) for n in dns] + [
        x509.IPAddress(ipaddress.ip_address(i)) for i in ips
    ]
    dev = re.sub(r"[^A-Za-z0-9._\-]+", "-", _device_id())[:64] or "cctv-device"
    csr = (
        x509.CertificateSigningRequestBuilder()
        .subject_name(x509.Name([
            x509.NameAttribute(NameOID.COMMON_NAME, dev),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "VisionLab"),
        ]))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(key, hashes.SHA256())
    )
    return csr.public_bytes(serialization.Encoding.PEM).decode("ascii")


def _request_cloud_cert(cloud_url: str, key: rsa.RSAPrivateKey,
                        dns: list[str], ips: list[str]) -> tuple[str, str]:
    csr_pem = _build_csr(key, dns, ips)
    token = _cloud_token()
    headers = {"X-Cloud-Token": token} if token else {}
    resp = requests.post(
        f"{cloud_url}/api/pki/sign",
        json={"csr": csr_pem, "device_id": _device_id()},
        headers=headers, timeout=SIGN_TIMEOUT,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"云端返回 {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    cert_pem = str(data.get("cert") or "")
    ca_pem = str(data.get("ca") or "")
    if not cert_pem or not ca_pem:
        raise RuntimeError("云端响应缺少证书内容")
    leaf = x509.load_pem_x509_certificate(cert_pem.encode("ascii"))
    ca = x509.load_pem_x509_certificate(ca_pem.encode("ascii"))
    if not _key_matches(leaf, key):
        raise RuntimeError("云端签发的证书与本地私钥不匹配")
    if not _signed_by(leaf, ca):
        raise RuntimeError("云端签发的证书链校验失败")
    if not _covers(leaf, dns, ips):
        raise RuntimeError("云端签发的证书 SAN 未覆盖当前地址")
    return cert_pem, ca_pem


def _cloud_root_fingerprint(cloud_url: str) -> str:
    """查询云端当前 Root CA 指纹（识别云服务器是否更换）；不可达或不支持返回空串。"""
    try:
        resp = requests.get(f"{cloud_url}/api/pki/info", timeout=CLOUD_INFO_TIMEOUT)
        if resp.status_code != 200:
            return ""
        return str(resp.json().get("sha256") or "").strip().lower()
    except Exception:
        return ""


def _self_sign(crt_path: Path, key: rsa.RSAPrivateKey,
               dns: list[str], ips: list[str]) -> None:
    days = 365
    try:
        days = max(30, min(825, int(os.getenv("CCTV_CERT_DAYS", "365") or 365)))
    except ValueError:
        days = 365
    now = dt.datetime.now(dt.timezone.utc)
    sans = [x509.DNSName(n) for n in dns] + [
        x509.IPAddress(ipaddress.ip_address(i)) for i in ips
    ]
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "cctv-radar-local")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=days))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=True,
            data_encipherment=False, key_agreement=False, key_cert_sign=False,
            crl_sign=False, encipher_only=False, decipher_only=False,
        ), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    _atomic_text(crt_path, cert.public_bytes(serialization.Encoding.PEM).decode("ascii"))


def ensure_https_cert(base_dir: Path, lan_ips: list[str]) -> tuple[Path, Path]:
    """确保证书可用：云端 CA 签发优先，失败时沿用有效旧证书或回退本地自签。"""
    cert_dir = base_dir / "certs"
    cert_dir.mkdir(parents=True, exist_ok=True)
    crt_path = cert_dir / "dev.crt"
    key_path = cert_dir / "dev.key"
    root_path = cert_dir / "root_ca.crt"
    key = _load_or_create_key(key_path)
    dns, ips = desired_sans(lan_ips, base_dir)
    leaf = _load_cert(crt_path)
    root = _load_cert(root_path)
    leaf_ok = bool(leaf and _key_matches(leaf, key) and _covers(leaf, dns, ips))
    leaf_long = leaf_ok and _valid_at_least(leaf, RENEW_BEFORE_DAYS)
    # 云端续签失败时只要现有证书未过期且私钥匹配就沿用（即使新地址不在旧 SAN 里）：
    # 保留可信任链总比覆盖成本地自签证书好，旧地址访问不受影响
    leaf_short = bool(leaf) and _key_matches(leaf, key) and leaf is not None \
        and _valid_at_least(leaf, 1)
    signed_by_root = bool(leaf and root and _signed_by(leaf, root))
    cloud = _cloud_url(base_dir)
    if leaf_long:
        if not cloud:
            return crt_path, key_path
        cloud_fp = _cloud_root_fingerprint(cloud)
        if cloud_fp:
            # 云端可达：仅当本地证书由当前云端的 Root CA 签发时才复用；
            # 服务器 IP 变更（Root CA 指纹不同）时重新向新服务器申请
            root_fp = root.fingerprint(hashes.SHA256()).hex().lower() if root is not None else ""
            if cloud_fp == root_fp:
                return crt_path, key_path
        elif signed_by_root:
            # 云端暂不可达/不支持查询：沿用已有云端证书
            return crt_path, key_path
    if cloud:
        try:
            cert_pem, ca_pem = _request_cloud_cert(cloud, key, dns, ips)
            _atomic_text(crt_path, cert_pem)
            _atomic_text(root_path, ca_pem)
            new_leaf = x509.load_pem_x509_certificate(cert_pem.encode("ascii"))
            log.info("HTTPS 证书已由云端 CA 签发：SAN=%s，到期 %s（访问前请在手机/电脑安装一次根证书）",
                     {"dns": dns, "ip": ips},
                     _not_after(new_leaf).astimezone().strftime("%Y-%m-%d"))
            return crt_path, key_path
        except Exception as exc:
            log.warning("申请云端 HTTPS 证书失败，%s: %s",
                        "沿用现有证书" if leaf_short else "回退本地自签证书", exc)
    if leaf_short:
        return crt_path, key_path
    _self_sign(crt_path, key, dns, ips)
    log.warning("使用本地自签名 HTTPS 证书：SAN=%s（手机/电脑首次访问需点“高级→继续访问”）",
                {"dns": dns, "ip": ips})
    return crt_path, key_path


def cert_info(base_dir: Path) -> dict:
    """当前 HTTPS 证书概要（诊断/页面展示用）。"""
    cert_dir = base_dir / "certs"
    leaf = _load_cert(cert_dir / "dev.crt")
    root = _load_cert(cert_dir / "root_ca.crt")
    if leaf is None:
        return {"present": False}
    dns, ips = _cert_sans(leaf)
    issued_by_cloud = bool(root and _signed_by(leaf, root))
    return {
        "present": True,
        "issuer": leaf.issuer.rfc4514_string(),
        "subject": leaf.subject.rfc4514_string(),
        "sha256": leaf.fingerprint(hashes.SHA256()).hex(),
        "sans": {"dns": sorted(dns), "ip": sorted(ips)},
        "not_before": _not_before(leaf).timestamp(),
        "not_after": _not_after(leaf).timestamp(),
        "cloud_issued": issued_by_cloud,
        "root_ca_available": root is not None,
    }
