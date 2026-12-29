"""Build a readable snapshot from the current Git working tree."""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).with_name("all_code.md")
LANGUAGES = {
    ".py": "python", ".sh": "bash", ".json": "json",
    ".toml": "toml", ".yaml": "yaml", ".yml": "yaml",
}


def core_files() -> list[Path]:
    candidates = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard",
         "--", "src", "scripts", "configs"], cwd=ROOT,
    )
    # Tracked files can also match rules added after they were committed.
    check = subprocess.run(
        ["git", "check-ignore", "--no-index", "-z", "--stdin"],
        cwd=ROOT, input=candidates, stdout=subprocess.PIPE,
    )
    if check.returncode not in (0, 1):
        check.check_returncode()
    names = set(candidates.split(b"\0")) - set(check.stdout.split(b"\0")) - {b""}
    files = []
    for name in sorted(names):
        path = ROOT / name.decode()
        if path.suffix in LANGUAGES and path.is_file() and path.resolve() == path:
            files.append(path)
    return files


def main() -> None:
    files = core_files()
    if not files:
        raise SystemExit("没有找到核心代码，已保留原快照")
    chunks = [b"# Core code v1\n\n"]
    for path in files:
        data = path.read_bytes()
        if b"\0" in data:
            raise ValueError(f"源码包含二进制数据: {path}")
        data.decode("utf-8")
        meta = json.dumps({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }, ensure_ascii=False)
        chunks.extend([
            f"<!-- BEGIN FILE {meta} -->\n```{LANGUAGES[path.suffix]}\n".encode(),
            data, b"\n```\n<!-- END FILE -->\n\n",
        ])
    chunks.append(f"<!-- END SNAPSHOT {len(files)} -->\n".encode())
    snapshot = b"".join(chunks)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    tag = f"{timestamp}-{hashlib.sha256(snapshot).hexdigest()[:12]}"
    OUTPUT.write_bytes(f"# SYNC TAG {tag}\n".encode() + snapshot)
    print(f"已汇总 {len(files)} 个文件到 {OUTPUT}，同步标签 {tag}")


if __name__ == "__main__":
    main()
