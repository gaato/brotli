# Copyright 2026 The Brotli Authors. All rights reserved.
#
# Distributed under MIT license.
# See file LICENSE for detail or copy at https://opensource.org/licenses/MIT

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import brotli
import pytest


def make_dictionary():
  # Same input as TestEncodeDecodeWithDictionary in go/cbrotli.
  return bytes((i * 7 + i * i * 5) % 256 for i in range(4096))


def test_dictionary_compression():
  raw = make_dictionary()
  encoded = brotli.compress(raw, quality=5, dictionary=raw)
  assert len(encoded) < len(brotli.compress(raw, quality=5)) // 2
  assert brotli.decompress(encoded, dictionary=raw) == raw


@pytest.mark.parametrize('size', range(1, 9))
def test_short_dictionary(size):
  raw = b'abcdefgh'[:size]
  message = raw * 17 + b'end'
  for dictionary in (raw, brotli.PreparedDictionary(raw)):
    encoded = brotli.compress(message, quality=5, dictionary=dictionary)
    assert brotli.decompress(encoded, dictionary=raw) == message
    decoder = brotli.Decompressor(dictionary=raw)
    assert decoder.process(encoded) == message
    assert decoder.is_finished()


def test_bytes_subclass_lifetime():
  class Raw(bytes):
    pass

  class Owner:
    pass

  raw = Raw(make_dictionary())
  raw.owner = Owner()
  owner = weakref.ref(raw.owner)
  prepared = brotli.PreparedDictionary(raw)
  encoder = brotli.Compressor(quality=5, dictionary=raw)
  decoder = brotli.Decompressor(dictionary=raw)
  # Retaining the subclass itself could keep an entire object graph alive.
  del raw
  gc.collect()
  assert owner() is None

  message = make_dictionary()[21:997]
  encoded = encoder.process(message) + encoder.finish()
  assert len(encoded) < len(brotli.compress(message, quality=5)) // 2
  assert decoder.process(encoded) == message
  assert decoder.is_finished()
  assert brotli.compress(message, quality=5, dictionary=prepared) == encoded


def test_cli_dictionary_stream():
  raw = make_dictionary()
  # brotli -q 5 -D dict -c < dict, where dict contains make_dictionary().
  encoded = bytes.fromhex('1fff0f002400e2b020750f000600')
  assert brotli.decompress(encoded, dictionary=raw) == raw
  with pytest.raises(brotli.error):
    brotli.decompress(encoded)
  with pytest.raises(brotli.error):
    brotli.decompress(encoded + b'extra', dictionary=raw)


def test_streaming_dictionary():
  raw = make_dictionary()
  encoder = brotli.Compressor(quality=5, dictionary=raw)
  decoder = brotli.Decompressor(dictionary=make_dictionary())
  del raw
  gc.collect()

  data = make_dictionary()[21:997]
  first = encoder.process(data) + encoder.flush()
  plain = brotli.Compressor(quality=5)
  assert len(first) < len(plain.process(data) + plain.flush()) // 2
  assert decoder.process(first) == data
  last = encoder.process(data * 128) + encoder.finish()
  decoded = decoder.process(last, output_buffer_limit=1024)
  assert not decoder.is_finished()
  while not decoder.is_finished():
    chunk = decoder.process(b'', output_buffer_limit=1024)
    assert chunk or decoder.is_finished()
    decoded += chunk
  assert decoded == data * 128


@pytest.mark.parametrize('dictionary', [None, b''])
def test_no_dictionary(dictionary):
  data = b'plain text'
  encoded = brotli.compress(data)
  assert brotli.compress(data, dictionary=dictionary) == encoded
  assert brotli.decompress(encoded, dictionary=dictionary) == data
  assert brotli.Decompressor(dictionary=dictionary).process(encoded) == data


@pytest.mark.parametrize('quality', [0, 1])
def test_fast_compression(quality):
  raw = make_dictionary()
  expected = brotli.compress(raw, quality=quality)
  for dictionary in (raw, brotli.PreparedDictionary(raw)):
    encoder = brotli.Compressor(quality=quality, dictionary=dictionary)
    with pytest.raises(brotli.error):
      encoder.__init__(quality=5, dictionary=b'other')
    assert encoder.process(raw) + encoder.finish() == expected
    assert brotli.decompress(expected, dictionary=raw) == raw
  with pytest.raises(TypeError):
    brotli.compress(raw, quality=quality, dictionary=bytearray(raw))


@pytest.mark.parametrize(
    'dictionary', ['text', bytearray(b'data'), memoryview(b'data'), 0]
)
def test_invalid_dictionary(dictionary):
  with pytest.raises(TypeError):
    brotli.compress(b'data', dictionary=dictionary)
  with pytest.raises(TypeError):
    brotli.Compressor(dictionary=dictionary)
  with pytest.raises(TypeError):
    brotli.decompress(b'', dictionary=dictionary)
  with pytest.raises(TypeError):
    brotli.Decompressor(dictionary=dictionary)


def test_keyword_only_dictionary():
  args = (brotli.MODE_GENERIC, 5, 22, 0, b'dict')
  with pytest.raises(TypeError):
    brotli.compress(b'data', *args)
  with pytest.raises(TypeError):
    brotli.Compressor(*args)
  with pytest.raises(TypeError):
    brotli.decompress(b'', b'dict')
  with pytest.raises(TypeError):
    brotli.Decompressor(b'dict')


@pytest.mark.parametrize('factory', [brotli.Compressor, brotli.Decompressor])
def test_dictionary_cannot_be_replaced(factory):
  stream = factory(dictionary=b'first')
  with pytest.raises(brotli.error):
    stream.__init__(dictionary=b'second')


def test_default_streams_without_init():
  class Encoder(brotli.Compressor):
    def __init__(self):
      pass

  class Decoder(brotli.Decompressor):
    def __init__(self):
      pass

  for encoder, decoder in (
      (Encoder(), Decoder()),
      (
          brotli.Compressor.__new__(brotli.Compressor),
          brotli.Decompressor.__new__(brotli.Decompressor),
      ),
  ):
    encoded = encoder.process(b'message') + encoder.finish()
    assert decoder.process(encoded) == b'message'
    assert decoder.is_finished()


def test_configure_unused_streams():
  raw = make_dictionary()
  encoder = brotli.Compressor(quality=0)
  decoder = brotli.Decompressor()
  assert decoder.can_accept_more_data()
  assert not decoder.is_finished()
  encoder.__init__(quality=5, dictionary=raw)
  decoder.__init__(dictionary=raw)
  encoded = encoder.process(raw) + encoder.finish()
  assert len(encoded) < len(brotli.compress(raw, quality=5)) // 2
  assert decoder.process(encoded) == raw


def test_reinit_after_processing():
  encoder = brotli.Compressor()
  decoder = brotli.Decompressor()
  first = encoder.process(b'first') + encoder.flush()
  assert decoder.process(first) == b'first'
  for stream in (encoder, decoder):
    with pytest.raises(brotli.error, match='already initialized'):
      stream.__init__()
    with pytest.raises(brotli.error, match='already initialized'):
      stream.__init__(dictionary=b'other')
  last = encoder.process(b'last') + encoder.finish()
  assert decoder.process(last) == b'last'
  assert decoder.is_finished()


@pytest.mark.parametrize('factory', [brotli.Compressor, brotli.Decompressor])
def test_reinit_after_failure(factory):
  stream = factory()
  with pytest.raises(TypeError):
    stream.process()
  with pytest.raises(brotli.error, match='unhealthy'):
    stream.__init__()
  with pytest.raises(brotli.error, match='unhealthy'):
    stream.process(b'')


def test_invalid_reinit_preserves_settings():
  raw = make_dictionary()
  encoder = brotli.Compressor(quality=0)
  decoder = brotli.Decompressor()
  with pytest.raises(TypeError):
    encoder.__init__(quality=5, dictionary='invalid')
  with pytest.raises(TypeError):
    decoder.__init__(dictionary='invalid')
  encoded = encoder.process(raw) + encoder.finish()
  assert encoded == brotli.compress(raw, quality=0)
  assert decoder.process(encoded) == raw


def test_reentrant_init():
  encoder = brotli.Compressor()

  class Quality:
    def __index__(self):
      with pytest.raises(brotli.error, match='encoder concurrent access'):
        encoder.__init__(dictionary=b'other')
      with pytest.raises(brotli.error):
        encoder.process(b'other')
      return 5

  encoder.__init__(quality=Quality())
  encoded = encoder.process(b'data') + encoder.finish()
  assert brotli.decompress(encoded) == b'data'


def test_reinit_during_decoder_process():
  decoder = brotli.Decompressor()

  class Limit:
    def __index__(self):
      with pytest.raises(brotli.error, match='decoder concurrent access'):
        decoder.__init__()
      return 1024

  encoded = brotli.compress(b'data')
  assert decoder.process(encoded, output_buffer_limit=Limit()) == b'data'
  assert decoder.is_finished()


def test_concurrent_init():
  raw = make_dictionary()
  encoder = brotli.Compressor()
  started = threading.Event()
  resume = threading.Event()

  class Quality:
    def __index__(self):
      started.set()
      if not resume.wait(10):
        raise TimeoutError('initialization did not resume')
      return 5

  with ThreadPoolExecutor(max_workers=1) as pool:
    init = pool.submit(encoder.__init__, quality=Quality(), dictionary=raw)
    try:
      assert started.wait(10)
      with pytest.raises(brotli.error, match='encoder concurrent access'):
        encoder.__init__()
      with pytest.raises(brotli.error, match='encoder concurrent access'):
        encoder.process(raw)
    finally:
      resume.set()
    init.result()

  encoded = encoder.process(raw) + encoder.finish()
  assert len(encoded) < len(brotli.compress(raw, quality=5)) // 2
  assert brotli.decompress(encoded, dictionary=raw) == raw


def test_prepared_dictionary_reuse():
  raw = make_dictionary()
  prepared = brotli.PreparedDictionary(raw)
  for quality in (5, 11, 5):
    message = raw[quality:1024]
    encoded = brotli.compress(message, quality=quality, dictionary=prepared)
    assert encoded == brotli.compress(message, quality=quality, dictionary=raw)
    assert len(encoded) < len(brotli.compress(message, quality=quality)) // 2
    assert brotli.decompress(encoded, dictionary=raw) == message


def test_prepared_dictionary_lifetime():
  raw = make_dictionary()
  prepared = brotli.PreparedDictionary(data=raw)
  del raw
  gc.collect()
  encoder = brotli.Compressor(quality=5, dictionary=prepared)
  del prepared
  gc.collect()
  message = make_dictionary()[21:997]
  encoded = encoder.process(message) + encoder.finish()
  assert len(encoded) < len(brotli.compress(message, quality=5)) // 2
  assert brotli.decompress(encoded, dictionary=make_dictionary()) == message


def test_shared_dictionary_concurrency():
  raw = make_dictionary()
  prepared = brotli.PreparedDictionary(raw)

  def roundtrip(offset):
    message = raw[offset:] + bytes([offset])
    encoder = brotli.Compressor(quality=5, dictionary=prepared)
    encoded = encoder.process(message) + encoder.finish()
    assert len(encoded) < len(brotli.compress(message, quality=5)) // 2
    assert brotli.decompress(encoded, dictionary=raw) == message

  with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(roundtrip, range(16)))


def test_prepared_dictionary_arguments():
  with pytest.raises(ValueError):
    brotli.PreparedDictionary(b'')
  for invalid in (None, 'text', bytearray(b'data'), memoryview(b'data')):
    with pytest.raises(TypeError):
      brotli.PreparedDictionary(invalid)

  prepared = brotli.PreparedDictionary(b'data')
  with pytest.raises(AttributeError):
    prepared.data = b'other'
  with pytest.raises(TypeError):
    class Subclass(brotli.PreparedDictionary):
      pass
  with pytest.raises(TypeError):
    brotli.Decompressor(dictionary=prepared)
  with pytest.raises(TypeError):
    brotli.decompress(b'', dictionary=prepared)
