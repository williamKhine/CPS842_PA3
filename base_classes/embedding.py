"""Optional GLoVE embeddings from an approved local file, ZIP, or URL."""
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np

class Embedding:
    def __init__(self, url, dim, vocab=None):
        self.url = str(url)
        self.dim = int(dim)
        self.vocab = None if vocab is None else set(vocab)
        self.OOV = '--OOV--'
        self.download()
        self.load()

    def download(self):
        parsed = urlparse(self.url)
        if parsed.scheme in ('http', 'https'):
            source = Path(parsed.path).name
            if not source:
                raise ValueError('Embedding URL must name a file.')
            source = Path(source)
            if not source.exists():
                urlretrieve(self.url, source)
        else:
            source = Path(self.url)
        if not source.is_file():
            raise FileNotFoundError(f'Embedding file not found: {source}')
        if source.suffix.lower() == '.zip':
            directory = source.with_suffix('')
            with ZipFile(source) as archive:
                matches = [name for name in archive.namelist()
                           if Path(name).name.endswith(f'.{self.dim}d.txt')]
                if len(matches) != 1:
                    raise ValueError(f'Expected exactly one {self.dim}d text file, got {matches}')
                directory.mkdir(parents=True, exist_ok=True)
                destination = directory / Path(matches[0]).name
                with archive.open(matches[0]) as src, destination.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src, dst)
                self.emb_file = destination
        else:
            self.emb_file = source

    def load(self):
        self.embeddings = {}
        with self.emb_file.open(encoding='utf-8') as f:
            for lineno, line in enumerate(f, 1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != self.dim + 1:
                    raise ValueError(f'Invalid embedding dimensions at line {lineno}')
                word = parts[0]
                if self.vocab is None or word in self.vocab:
                    self.embeddings[word] = np.array(parts[1:], dtype=float)
        self.embeddings[self.OOV] = np.zeros(self.dim)

    def __getitem__(self, token):
        return self.embeddings.get(token, self.embeddings[self.OOV])
