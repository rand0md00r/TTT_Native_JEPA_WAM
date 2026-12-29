"""Restore all_code.md into a new directory using only the standard library."""

import argparse
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path


def read_snapshot(source: Path) -> dict[Path, bytes]:
    snapshot = source.read_bytes()
    if snapshot.startswith(b"# SYNC TAG "):
        header, _, snapshot = snapshot.partition(b"\n")
        match = re.fullmatch(rb"# SYNC TAG [0-9]{8}T[0-9]{6}\.[0-9]{6}Z-([0-9a-f]{12})", header)
        if not match or match[1] != hashlib.sha256(snapshot).hexdigest()[:12].encode():
            raise ValueError("同步标签格式错误或快照内容不匹配")
    stream = BytesIO(snapshot)
    if stream.readline() != b"# Core code v1\n" or stream.readline() != b"\n":
        raise ValueError("无法识别快照格式")
    files = {}
    prefix, suffix = b"<!-- BEGIN FILE ", b" -->\n"
    end = b"\n```\n<!-- END FILE -->\n\n"
    while header := stream.readline():
        if header == f"<!-- END SNAPSHOT {len(files)} -->\n".encode() and not stream.read(1):
            break
        if not header.startswith(prefix) or not header.endswith(suffix):
            raise ValueError("文件起始标记损坏")
        meta = json.loads(header[len(prefix):-len(suffix)])
        path = Path(meta["path"])
        if (not path.parts or path.parts[0] not in {"src", "scripts", "configs"}
                or ".." in path.parts or path in files):
            raise ValueError(f"非法或重复路径: {path}")
        size = meta["bytes"]
        if type(size) is not int or size < 0 or not stream.readline().startswith(b"```"):
            raise ValueError(f"文件头损坏: {path}")
        # Length framing keeps marker-like lines inside source code unambiguous.
        data = stream.read(size)
        if stream.read(len(end)) != end or hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"文件不完整或校验失败: {path}")
        files[path] = data
    else:
        raise ValueError("缺少快照结束标记")
    if not files:
        raise ValueError("快照为空")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, default=Path(__file__).with_name("all_code.md"))
    parser.add_argument("-o", "--output", type=Path, default=Path(__file__).with_name("decoded"))
    args = parser.parse_args()
    files = read_snapshot(args.input)
    if args.output.exists():
        parser.error(f"{args.output} 已存在，请用 -o 指定新目录")
    args.output.mkdir(parents=True)
    for path, data in files.items():
        target = args.output / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(data)
    print(f"已还原 {len(files)} 个文件到 {args.output}")


if __name__ == "__main__":
    main()
