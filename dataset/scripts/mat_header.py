"""Read uncompressed little-endian MAT v5 metadata and inspect signal storage."""
from dataclasses import dataclass
from math import prod
from pathlib import Path
import struct

@dataclass
class Element:
    kind: int
    start: int
    size: int
    end: int

class MatHeader:
    def __init__(self, stream, size):
        self.stream = stream
        self.size = size

    def element(self, pos):
        self.stream.seek(pos)
        first, second = struct.unpack('<II', self.stream.read(8))
        if first >> 16:
            kind, size = first & 65535, first >> 16
            if size > 4:
                raise ValueError('Invalid small element')
            return Element(kind, pos + 4, size, pos + 8)
        end = pos + 8 + ((second + 7) // 8) * 8
        if end > self.size:
            raise ValueError('Truncated element')
        return Element(first, pos + 8, second, end)

    def data(self, el):
        if el.size > 2_000_000:
            raise ValueError('Metadata field too large')
        self.stream.seek(el.start)
        return self.stream.read(el.size)

    def matrix(self, el, wanted=None, signal=False):
        if el.kind != 14:
            raise ValueError('Expected uncompressed MAT matrix')
        if not el.size:
            return '', None
        flags = self.element(el.start)
        dims = self.element(flags.end)
        name = self.element(dims.end)
        cls = self.data(flags)[0]
        shape = tuple(v[0] for v in struct.iter_unpack('<i', self.data(dims)))
        key = self.data(name).decode('ascii')
        if wanted is not None and key and key not in ('EEG', 'chanlocs') and key not in wanted:
            return key, None
        if not prod(shape):
            return key, None
        content = self.element(name.end)
        if cls == 2:
            width = struct.unpack('<i', self.data(content))[0]
            names = self.element(content.end)
            raw = self.data(names)
            fields = [raw[i:i+width].split(b'\0')[0].decode('ascii')
                      for i in range(0, len(raw), width)]
            rows = []
            pos = names.end
            for _ in range(prod(shape)):
                row = {}
                for field in fields:
                    child = self.element(pos)
                    if wanted is None or field in wanted:
                        _, row[field] = self.matrix(child, wanted={'labels', 'X', 'Y', 'Z'} if field == 'chanlocs' else None, signal=field == 'data')
                    pos = child.end
                rows.append(row)
            return key, rows[0] if prod(shape) == 1 else rows
        if cls == 4:
            encoding = {4:'utf-16-le', 17:'utf-16-le', 18:'utf-32-le'}.get(content.kind, 'utf-8')
            return key, self.data(content).decode(encoding, errors='replace').strip('\0 ')
        if signal:
            return key, (shape, content.kind, content.size, content.start)
        formats = {1:'b', 2:'B', 3:'h', 4:'H', 5:'i', 6:'I', 7:'f', 9:'d', 12:'q', 13:'Q'}
        if cls in range(6, 16) and content.kind in formats and prod(shape) <= 64:
            vals = [v[0] for v in struct.iter_unpack('<'+formats[content.kind], self.data(content))]
            return key, vals[0] if len(vals) == 1 else vals
        return key, None

def read_header(path):
    wanted = set('nbchan pnts trials srate ref data chanlocs xmin xmax'.split())
    with path.open('rb') as stream:
        length = path.stat().st_size
        parser = MatHeader(stream, length)
        stream.seek(126)
        if stream.read(2) != b'IM':
            raise ValueError('Unsupported MAT endian/version')
        pos = 128
        info = {}
        while pos < length:
            el = parser.element(pos)
            name = parser.element(parser.element(parser.element(el.start).end).end)
            key = parser.data(name).decode('ascii')
            if key == 'EEG':
                _, info = parser.matrix(el, wanted=wanted)
                break
            if key in wanted:
                _, info[key] = parser.matrix(el, wanted={'labels', 'X', 'Y', 'Z'} if key == 'chanlocs' else None, signal=key == 'data')
            pos = el.end
        n, samples, trials, hz = (info[k] for k in ('nbchan','pnts','trials','srate'))
        if min(n, samples, trials, hz) <= 0:
            raise ValueError('Nonpositive header dimension')
        locs = info.get('chanlocs') or []
        locs = [locs] if isinstance(locs, dict) else locs
        labels = [r.get('labels') or '' for r in locs]
        xyz = sum(all(isinstance(r.get(k), (int,float)) for k in 'XYZ') for r in locs)
        error = ''; signal = info.get('data')
        expected = int(n * samples * trials)
        if isinstance(signal, str):
            companion = path.with_name(Path(signal.replace('\\','/')).name)
            if not companion.is_file():
                error = 'Referenced FDT absent'
            elif companion.stat().st_size != expected * 4:
                error = 'FDT length mismatch'
            storage = 'external float32'
        elif isinstance(signal, tuple):
            shape, kind, size, _ = signal
            width = {1:1,2:1,3:2,4:2,5:4,6:4,7:4,9:8,12:8,13:8}.get(kind)
            if not width or prod(shape) != expected or size != expected * width or shape[0] != n:
                raise ValueError('Embedded data dimensions or byte count mismatch')
            storage = 'embedded MAT'
        else:
            raise ValueError('Unsupported EEG signal pointer')
        return dict(channels=n, samples=samples, trials=trials, hz=hz,
                    duration=samples*trials/hz, reference=info.get('ref'),
                    storage=storage, labels=labels, xyz=xyz, error=error, coordinates=locs)
