This directory contains the code for the Python `brotli` module,
and roundtrip tests.

Only Python 3.10+ is supported.

We provide a `Makefile` to simplify common development commands.

### Installation

If you just want to install the latest release of the Python `brotli`
module, we recommend installing from [PyPI][]:

    $ pip install brotli

Alternatively, you may install directly from source by running the
following command from this directory:

    $ make install

If you already have native Brotli installed on your system and want to use
this one instead of the vendored sources, you should set
the `USE_SYSTEM_BROTLI=1` environment variable when building the wheel,
like this:

    $ USE_SYSTEM_BROTLI=1 pip install brotli --no-binary brotli

For system builds, `pkg-config` must find version 1.1.0 or later of
`libbrotlicommon`, `libbrotlienc`, and `libbrotlidec`. On Fedora, install
the development package with the following command.

    $ dnf install brotli brotli-devel

The bundled encoder uses `BROTLI_ENCODER_CLEANUP_ON_OOM` so Python can
raise an exception on allocation failure. A system encoder may terminate
the process instead, depending on its build settings.

### Using a shared dictionary

To compress similar messages independently, pass a common sequence of
bytes as a raw LZ77 prefix dictionary.

```python
import brotli

raw = b'{"name":"example","status":"pending"}'
message = b'{"name":"example","status":"complete"}'
encoded = brotli.compress(message, dictionary=raw)
assert brotli.decompress(encoded, dictionary=raw) == message
```

Always give the decoder the same bytes. The stream contains neither the
dictionary nor its identifier. A missing or mismatched dictionary can
produce incorrect output without raising an error.

To reuse the encoder's lookup tables across streams, prepare the dictionary
once. Independent compressors can share it across threads.

```python
prepared = brotli.PreparedDictionary(raw)
for message in (b'{"name":"alice","status":"pending"}',
                b'{"name":"bob","status":"complete"}'):
    encoded = brotli.compress(message, dictionary=prepared)
    assert brotli.decompress(encoded, dictionary=raw) == message
```

Passing `None` or `b''` disables the dictionary. `PreparedDictionary` requires
non-empty `bytes`. The size limit is 2 GiB minus one byte on 64-bit builds
and 128 MiB on 32-bit builds. At qualities 0 and 1 the encoder validates
the dictionary but skips preparation and use.

For streaming, pass `dictionary=` when creating a new `Compressor` or
`Decompressor` for each stream. Only an unused stream without a dictionary
can be reinitialized. Invalid arguments to `__init__()` leave the previous
settings intact. If `process()` fails to parse its arguments, calling
`__init__()` again raises `brotli.error`.

### Development

You may run the following commands from this directory:

    $ make          # Build the module in-place

    $ make test     # Test the module

    $ make clean    # Remove all temporary files and build output

If you wish to make the module available while still being
able to edit the source files, you can use the `setuptools`
"[development mode][]":

    $ make develop  # Install the module in "development mode"

### Code Style

Brotli code follows the [Google Python Style Guide][].
To automatically format your code, first install [YAPF][]:

    $ pip install yapf

Then, to format all files in the project, you can run:

    $ make fix      # Automatically format code

See the [YAPF usage][] documentation for more information.

[PyPI]: https://pypi.org/project/Brotli/
[development mode]: https://setuptools.readthedocs.io/en/latest/setuptools.html#development-mode
[Google Python Style Guide]: https://google.github.io/styleguide/pyguide.html
[YAPF]: https://github.com/google/yapf
[YAPF usage]: https://github.com/google/yapf#usage
