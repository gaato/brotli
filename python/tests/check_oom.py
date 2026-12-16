# Copyright 2026 The Brotli Authors. All rights reserved.
#
# Distributed under MIT license.
# See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

"""Test allocation failures in the in-place bundled Python build on Linux."""

import os
import resource
import subprocess
import sys
from pathlib import Path


def check(case):
  python_dir = Path(__file__).resolve().parents[1]
  sys.path.insert(0, str(python_dir))
  import _brotli
  import brotli

  assert Path(_brotli.__file__).resolve().parent == python_dir
  assert b'/libbrotlienc.so' not in Path('/proc/self/maps').read_bytes()

  # Allow for the interpreter and input, but leave less than the 32 MiB
  # needed for the encoder's temporary dictionary table.
  mib = 1024 * 1024
  data = b'x' * (8 * mib)
  pages = int(Path('/proc/self/statm').read_text().split()[0])
  limit = pages * os.sysconf('SC_PAGE_SIZE') + 16 * mib
  resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

  if case in ('0', '1'):
    # The fast encoders should never prepare the dictionary.
    encoded = brotli.compress(b'test', quality=int(case), dictionary=data)
    assert brotli.decompress(encoded, dictionary=data) == b'test'
  else:
    try:
      if case == 'prepared':
        brotli.PreparedDictionary(data)
      elif case == 'compressor':
        brotli.Compressor(quality=5, dictionary=data)
      elif case == 'compress':
        brotli.compress(b'test', quality=5, dictionary=data)
      elif case == 'plain':
        brotli.compress(data, quality=11)
      else:
        raise ValueError(case)
    except brotli.error as error:
      if case == 'plain':
        assert 'encoder failed' in str(error)
      else:
        assert 'failed to prepare dictionary' in str(error)
    else:
      raise AssertionError(f'{case} unexpectedly succeeded')

  assert brotli.decompress(brotli.compress(b'ok', quality=1)) == b'ok'


if __name__ == '__main__':
  if len(sys.argv) == 2:
    check(sys.argv[1])
    print('ok')
  else:
    # Isolate each address-space limit and detect exit() in the C library.
    for case in ('prepared', 'compressor', 'compress', '0', '1', 'plain'):
      child = subprocess.run(
          [sys.executable, '-I', __file__, case],
          stdout=subprocess.PIPE,
          check=True,
          timeout=30,
      )
      assert child.stdout.strip() == b'ok', f'{case} did not finish'
