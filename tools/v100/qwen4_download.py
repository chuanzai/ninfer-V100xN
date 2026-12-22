"""Public FC32 release installer. All file identities are pinned locally."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from urllib.request import Request, urlopen

if __package__:
    from .launcher_command import QWEN4_INDEX, QWEN4_W8_MODEL
else:
    from launcher_command import QWEN4_INDEX, QWEN4_W8_MODEL

REPO = 'tuxjhtd/Qwen4-35B-A3B-NVFP4-NInfer'
REV = '1a9ff21de591c2f11b2b48c604c4d8ef999dff7f'
HOSTS = {'hf': 'https://huggingface.co', 'mirror': 'https://hf-mirror.com'}
BASE = 'qwen4_35b_a3b_nvfp4_w8g128_n8k16_w13k32_mtp_w2k4_hcx_w16_draft_fc32.ninfer'
MTP = 'mtp-1208/mtp-1208.bin.zst'
INDEX = 'mtp-1208/tp4-index.bin.zst'
SIZE = 46101723148
BLOCK = 8 << 20
FILES = {
    BASE: (SIZE, 'dd6da7b10a03d3ec0224c1a81b4e0562309fa82332a464d1db03f58d2dd8db36'),
    MTP: (1340954978, 'a93cf25b2bb49b39a787ca06b0b8aad01cb3a1ecb5d0a99f1b310db860666dea'),
    INDEX: (1337417727, 'c24037f04c48724729e1fb002bb35e73bd379cf5f7ef7957df79918d6882d985'),
    QWEN4_W8_MODEL: (SIZE, '9d2a8c447c463c9e4df25e6075ef2cc1ceb358ac75014fb12a654402cc8d0751'),
    QWEN4_INDEX: (47788003328, '6a5e4a5099ad1dc95cacffe67556d0b8b18199ddce8d0b8fe03fa1276c53c178'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Repository-owned patch formats from the pinned mtp-1208 release.
def apply_mtp(src, dst, patch):
    original = hashlib.sha256()
    updated = hashlib.sha256()

    def copy_range(length, replace=False):
        require(length >= 0, "Overlapping tensor offsets")
        before, after = hashlib.sha256(), hashlib.sha256()
        while length:
            count = min(length, BLOCK)
            data = src.read(count)
            require(len(data) == count, "Truncated base model")
            original.update(data)
            if replace:
                before.update(data)
                data = patch.read(count)
                require(len(data) == count, "Truncated patch")
                after.update(data)
            updated.update(data)
            dst.write(data)
            length -= count
        return before.hexdigest(), after.hexdigest()

    header_size = int.from_bytes(src.read(16)[8:], "little")
    require(0 < header_size < 64 << 20, "Invalid model header")
    objects = json.loads(src.read(header_size))["objects"]
    offset = (16 + header_size + 4095) // 4096 * 4096
    src.seek(0)
    tensors = [x for x in objects if x["name"].startswith(
        ("native/mtp/", "experimental/hcx-w16/draft/"))]
    require(len(tensors) == 45, "Unexpected MTP inventory")
    for tensor in tensors:
        name, size, old, new = json.loads(patch.readline(4096))
        require(name == tensor["name"] and size == tensor["bytes"], "Tensor mismatch")
        copy_range(offset + tensor["offset"] - src.tell())
        require(copy_range(size, True) == (old, new), f"Checksum mismatch for {name}")
    require(not patch.read(1), "Unexpected trailing patch bytes")
    copy_range(SIZE - src.tell())
    require(original.hexdigest() == FILES[BASE][1], "Incorrect base SHA-256")
    require(updated.hexdigest() == FILES[QWEN4_W8_MODEL][1], "Incorrect output SHA-256")


def header(stream):
    prefix = stream.read(16)
    n = int.from_bytes(prefix[8:], "little")
    require(prefix[:8] == b"NINFER\0\2" and 0 < n < 64 << 20, "Invalid header")
    size = (16 + n + 4095) // 4096 * 4096
    data = prefix + stream.read(size - 16)
    return data, json.loads(data[16:16+n])["objects"]


def apply_index(src, dst, patch):
    head, objects = header(src)
    source = {x["name"]: x for x in objects}
    source["native/mtp/lm_head/weight"] = source.pop("native/lm_head/weight")
    new_head, target = header(patch)
    updated = hashlib.sha256()

    def emit(data):
        dst.write(data)
        updated.update(data)

    emit(new_head)
    for obj in target:
        gap = len(new_head) + obj["offset"] - dst.tell()
        require(0 <= gap <= 4096, "Invalid alignment")
        emit(bytes(gap))
        old = source.pop(obj["name"], None)
        stream = patch
        if old is not None:
            require(all(old.get(k) == obj.get(k) for k in
                        ("shape", "layout", "format", "bytes")), "Incompatible object")
            src.seek(len(head) + old["offset"])
            stream = src
        length = obj["bytes"]
        while length:
            n = min(length, BLOCK)
            data = stream.read(n)
            require(len(data) == n, "Truncated input")
            emit(data)
            length -= n
    require(not source and not patch.read(1), "Unexpected extra data")
    require(dst.tell() == FILES[QWEN4_INDEX][0], "Unexpected output size")
    require(updated.hexdigest() == FILES[QWEN4_INDEX][1], "Incorrect output SHA-256")


class _Writer:
    def __init__(self, file, progress):
        self.file = file
        self.progress = progress

    def tell(self):
        return self.file.tell()

    def write(self, data):
        self.file.write(data)
        self.progress(self.tell())


class ModelDownload:
    def __init__(self, repo):
        self.folder = repo / 'models/qwen4'
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.worker = None
        self.state = dict(active=False, phase='idle', folder=str(self.folder))

    def status(self):
        with self.lock:
            return self.state.copy()

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def cancel(self):
        self.cancelled.set()

    def start(self, folder, variant, source):
        require(isinstance(folder, str) and folder.strip(), '请输入保存目录')
        root = Path(folder.strip()).expanduser()
        require(root.is_absolute(), '请输入 WebUI 所在机器上的绝对路径')
        require(variant in ('direct', 'bf16', 'w8') and source in HOSTS, '未知下载选项')
        with self.lock:
            require(not self.state['active'], '已有下载任务进行中')
            self.cancelled.clear()
            self.state = dict(active=True, phase='检查文件', folder=str(root), variant=variant,
                              source=source, done=0, total=0, message='')
            self.worker = threading.Thread(target=self.run, args=(root, variant, source), daemon=True)
            self.worker.start()

    def close(self):
        self.cancel()
        if self.worker:
            self.worker.join(timeout=5)

    def progress(self, done):
        if self.cancelled.is_set():
            raise InterruptedError('已暂停，下载分片已保留。合成阶段需重新开始。')
        self.update(done=done)

    def stage(self, name, phase):
        self.update(phase=phase, message=Path(name).name, done=0, total=FILES[name][0])
        self.progress(0)

    def verify(self, path, name):
        self.stage(name, '校验 SHA-256')
        size, digest = FILES[name]
        require(path.stat().st_size == size, f'文件大小不符，请检查 {path}')
        h = hashlib.sha256()
        with path.open('rb') as f:
            while block := f.read(BLOCK):
                h.update(block)
                self.progress(f.tell())
        require(h.hexdigest() == digest, f'SHA-256 不符，请移走错误文件后重试：{path}')

    @staticmethod
    def partial(path):
        return path.with_suffix(path.suffix + '.part')

    def fetch(self, root, name, source):
        path = root / name
        if path.exists():
            self.verify(path, name)
            return
        path.parent.mkdir(exist_ok=True)
        part = self.partial(path)
        require(not part.is_symlink(), f'下载分片不能是符号链接：{part}')
        size = FILES[name][0]
        revision = 'main' if name == QWEN4_INDEX else REV
        url = f'{HOSTS[source]}/{REPO}/resolve/{revision}/{name}'
        for attempt in range(3):
            self.stage(name, '下载' if not attempt else f'重试 {attempt}/2')
            offset = part.stat().st_size if part.exists() else 0
            self.progress(offset)
            if offset >= size:
                break
            request = Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
            try:
                with urlopen(request, timeout=45) as response:
                    if response.status == 206:
                        require(response.headers.get('Content-Range') == f'bytes {offset}-{size-1}/{size}',
                                '下载源返回的分片范围不符，请切换下载源')
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise ValueError(f'HTTP {response.status}')
                    with part.open('ab' if offset else 'wb') as f:
                        while data := response.read(1 << 20):
                            require(f.tell() + len(data) <= size, '下载超过预期大小')
                            f.write(data)
                            self.progress(f.tell())
                        if f.tell() != size:
                            raise OSError('下载提前结束')
                break
            except InterruptedError:
                raise
            except (OSError, http.client.HTTPException):
                if attempt == 2:
                    raise
                self.cancelled.wait(2 ** attempt)
        try:
            self.verify(part, name)
        except ValueError as error:
            # Discard only a rejected download fragment, never a finished model.
            part.unlink()
            raise ValueError(f'{path.name} SHA-256 校验失败，已移除损坏的分片，请重试或切换下载源') from error
        os.link(part, path)
        part.unlink()

    def assemble(self, root, base, patch, output, transfer):
        self.stage(output, '合成并校验')
        with tempfile.TemporaryDirectory(dir=root) as folder:
            temp = Path(folder) / 'model.partial'
            with (root / base).open('rb') as src, temp.open('xb') as dst:
                with subprocess.Popen(['zstd', '-dc', '--', str(root / patch)], stdout=subprocess.PIPE) as proc:
                    try:
                        transfer(src, _Writer(dst, self.progress), proc.stdout)
                        require(proc.wait() == 0, 'zstd 解压失败')
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                dst.flush()
                os.fsync(dst.fileno())
            os.link(temp, root / output)

    def run(self, root, variant, source):
        output = QWEN4_W8_MODEL if variant == 'w8' else QWEN4_INDEX
        try:
            root.mkdir(parents=True, exist_ok=True)
            if (root / output).exists():
                self.verify(root / output, output)
            else:
                direct = variant == 'direct'
                if not direct:
                    require(shutil.which('zstd'), '请先在 WebUI 所在机器安装 zstd')
                need_w8 = not direct and not (root / QWEN4_W8_MODEL).exists()
                names = [output] if direct else []
                if need_w8:
                    names += [BASE, MTP, QWEN4_W8_MODEL]
                if variant == 'bf16':
                    names += [INDEX, QWEN4_INDEX]
                needed = 0
                for name in names:
                    path = root / name
                    if path.exists():
                        continue
                    needed += FILES[name][0]
                    part = self.partial(path)
                    if (direct or name in (BASE, MTP, INDEX)) and part.is_file():
                        needed -= min(FILES[name][0], part.stat().st_size)
                free = shutil.disk_usage(root).free
                require(free >= needed, f'空间不足，需要 {needed / 2**30:.1f} GiB，可用 {free / 2**30:.1f} GiB')
                if direct:
                    self.fetch(root, output, source)
                elif need_w8:
                    self.fetch(root, BASE, source)
                    self.fetch(root, MTP, source)
                    self.assemble(root, BASE, MTP, QWEN4_W8_MODEL, apply_mtp)
                else:
                    self.verify(root / QWEN4_W8_MODEL, QWEN4_W8_MODEL)
                if variant == 'bf16':
                    self.fetch(root, INDEX, source)
                    self.assemble(root, QWEN4_W8_MODEL, INDEX, QWEN4_INDEX, apply_index)
            self.update(active=False, phase='完成', message=str(root / output), path=str(root / output))
        except InterruptedError as error:
            self.update(active=False, phase='已暂停', message=str(error))
        except Exception as error:
            self.update(active=False, phase='失败', message=str(error) or type(error).__name__)
