"""Upload full feature packs + code to A100 server and provide SFTP sync helpers."""

import argparse
import os
from pathlib import Path

import paramiko

HOST = "172.22.229.78"
PORT = 5553
USER = "root"
PASS = "zyl910"
REMOTE_ROOT = "/data/autodl-tmp/zero_shot2_rev"
LOCAL_ROOT = Path(r"D:\zero-shot2")


def connect():
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=20)
    return client


def ensure_remote_dir(sftp, remote_dir):
    parts = [p for p in remote_dir.split("/") if p]
    cur = ""
    for p in parts:
        cur = cur + "/" + p
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def upload_file(sftp, local_path: Path, remote_path: str):
    parent_dir = remote_path.rsplit("/", 1)[0]
    ensure_remote_dir(sftp, parent_dir)
    local_size = local_path.stat().st_size
    try:
        st = sftp.stat(remote_path)
        if st.st_size == local_size and local_path.suffix == ".pth":
            print(f"  [SKIP] {remote_path} (same size {local_size})", flush=True)
            return
    except FileNotFoundError:
        pass
    print(f"  [PUT ] {local_path.name} ({local_size / 1e6:.2f} MB) -> {remote_path}", flush=True)
    sftp.put(str(local_path), remote_path)


def download_dir(sftp, remote_dir: str, local_dir: Path):
    local_dir.mkdir(parents=True, exist_ok=True)
    for entry in sftp.listdir_attr(remote_dir):
        rpath = remote_dir.rstrip("/") + "/" + entry.filename
        lpath = local_dir / entry.filename
        if (entry.st_mode & 0o170000) == 0o040000:
            download_dir(sftp, rpath, lpath)
        else:
            print(f"  [GET ] {rpath} ({entry.st_size / 1e3:.1f} KB) -> {lpath}", flush=True)
            sftp.get(rpath, str(lpath))


def upload_all():
    c = connect()
    sftp = c.open_sftp()
    print("=== Uploading code & full feature packs to A100 server ===", flush=True)
    # 1. src/*.py
    for p in (LOCAL_ROOT / "src").glob("*.py"):
        upload_file(sftp, p, f"{REMOTE_ROOT}/src/{p.name}")
    # 2. scripts/revision/*.py and *.sh
    for p in list((LOCAL_ROOT / "scripts" / "revision").glob("*.py")) + list((LOCAL_ROOT / "scripts" / "revision").glob("*.sh")):
        if p.suffix == ".sh":
            # Normalize CRLF -> LF on upload for shell scripts
            txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
            p.write_bytes(txt.encode("utf-8"))
        upload_file(sftp, p, f"{REMOTE_ROOT}/scripts/revision/{p.name}")
    # 3. data/full_packs/*.pth
    for p in (LOCAL_ROOT / "data" / "full_packs").glob("*.pth"):
        upload_file(sftp, p, f"{REMOTE_ROOT}/data/full_packs/{p.name}")
    # 4. data/descriptions/*.tsv
    for p in (LOCAL_ROOT / "data" / "descriptions").glob("*.tsv"):
        upload_file(sftp, p, f"{REMOTE_ROOT}/data/descriptions/{p.name}")
    sftp.close()
    c.close()
    print("Upload complete.", flush=True)


def download_outputs():
    c = connect()
    sftp = c.open_sftp()
    print("=== Downloading revision outputs from A100 server ===", flush=True)
    download_dir(sftp, f"{REMOTE_ROOT}/outputs/revision", LOCAL_ROOT / "outputs" / "revision")
    sftp.close()
    c.close()
    print("Download complete.", flush=True)


def run_remote(cmd: str):
    cmd = cmd.replace("\r\n", "\n")
    c = connect()
    _, out, err = c.exec_command(cmd)
    for line in iter(out.readline, ""):
        print(line, end="", flush=True)
    e = err.read().decode(errors="replace").strip()
    if e:
        print("STDERR:\n", e, flush=True)
    code = out.channel.recv_exit_status()
    c.close()
    return code


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["upload", "download", "exec"])
    parser.add_argument("--cmd", default="")
    args = parser.parse_args()
    if args.action == "upload":
        upload_all()
    elif args.action == "download":
        download_outputs()
    elif args.action == "exec":
        code = run_remote(args.cmd)
        raise SystemExit(code)


if __name__ == "__main__":
    main()
