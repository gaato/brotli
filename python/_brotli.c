#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define PY_SSIZE_T_CLEAN 1
#include <Python.h>
#include <bytesobject.h>
#include <structmember.h>

#include <brotli/types.h>
#include <brotli/decode.h>
#include <brotli/encode.h>
#include <brotli/shared_dictionary.h>

// 3.9  end-of-life is 2025-10-31.
// 3.10 end-of-life is 2026-10.
// 3.11 end-of-life is 2027-10.
// 3.12 end-of-life is 2028-10.
// 3.13 end-of-life is 2029-10.
// 3.14 end-of-life is 2030-10.
#if PY_MAJOR_VERSION < 3 || (PY_MAJOR_VERSION == 3 && PY_MINOR_VERSION < 10)
#error "Only Python 3.10+ is supported"
#endif

/*
Decoder / encoder nature does not support concurrent access. Attempt to enter
concurrently will result in an exception.

"Critical" parts used in prologues to ensure that only one thread enters.
For consistency, we use them in epilogues as well. "Critical" is essential for
free-threaded. In GIL environment those rendered as a scope (i.e. `{` and `}`).

NB: `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` are still required to
unblock the stop-the-world GC.
*/
#ifdef Py_GIL_DISABLED
#if PY_MAJOR_VERSION < 3 || (PY_MAJOR_VERSION == 3 && PY_MINOR_VERSION < 13)
#error "Critical sections are only available in Python 3.13+"
#endif
#define BROTLI_CRITICAL_START Py_BEGIN_CRITICAL_SECTION(self)
#define BROTLI_CRITICAL_END Py_END_CRITICAL_SECTION()
#else
#define BROTLI_CRITICAL_START {
#define BROTLI_CRITICAL_END }
#endif

static const char kErrorAttr[] = "error";
static const char kModuleAttr[] = "_module";

/* Keep the native type per interpreter, independent of the writable module
   attribute used to expose it to Python. */
typedef struct {
  PyTypeObject* prepared_type;
} BrotliModuleState;

static struct PyModuleDef brotli_module;

static const char kInvalidBufferError[] =
    "brotli: data must be a C-contiguous buffer";
static const char kOomError[] = "brotli: unable to allocate memory";
static const char kReinitError[] = "brotli: stream already initialized";
static const char kPrepareDictionaryError[] =
    "brotli: failed to prepare dictionary";
static const char kAttachDictionaryError[] =
    "brotli: failed to attach dictionary";
static const char kCompressCreateError[] =
    "brotli: failed to create native encoder instance";
static const char kCompressUnhealthyError[] = "brotli: encoder is unhealthy";
static const char kCompressConcurrentError[] =
    "brotli: encoder concurrent access";
static const char kCompressError[] = "brotli: encoder failed";
static const char kInvalidModeError[] = "brotli: invalid mode";
static const char kInvalidQualityError[] =
    "brotli: invalid quality; range is 0 to 11";
static const char kInvalidLgwinError[] =
    "brotli: invalid lgwin; range is 10 to 24";
static const char kInvalidLgblockError[] =
    "brotli: invalid lgblock; range is 16 to 24, or 0";
static const char kDecompressCreateError[] =
    "brotli: failed to create native decoder instance";
static const char kDecompressUnhealthyError[] = "brotli: decoder is unhealthy";
static const char kDecompressConcurrentError[] =
    "brotli: decoder concurrent access";
static const char kDecompressSinkError[] =
    "brotli: decoder process called with data when 'can_accept_more_data()' is "
    "False";
static const char kDecompressError[] = "brotli: decoder failed";

/* clang-format off */
PyDoc_STRVAR(brotli_error_doc,
"An error occurred in the Brotli implementation.");
PyDoc_STRVAR(brotli_PreparedDictionary_doc,
"PreparedDictionary(data)\n"
"\n"
"Prepare non-empty bytes as a reusable raw LZ77 prefix dictionary.\n"
"The result can be shared by independent compressors. Pass the original\n"
"bytes to the decoder.\n"
"\n"
"Raises:\n"
"  TypeError: If data is not bytes.\n"
"  ValueError: If data is empty or exceeds the dictionary size limit.\n"
"  brotli.error: If dictionary preparation fails.\n");
PyDoc_STRVAR(brotli_Compressor_doc,
"Compress a byte string. Create a new compressor for each stream.\n"
"Invalid arguments to __init__() leave the previous settings unchanged.\n"
"\n"
"Signature:\n"
"  Compressor(mode=MODE_GENERIC, quality=11, lgwin=22, lgblock=0, *,\n"
"             dictionary=None)\n"
"\n"
"Args:\n"
"  mode (int): The compression mode can be MODE_GENERIC (default),\n"
"    MODE_TEXT (for UTF-8 format text input) or MODE_FONT (for WOFF 2.0).\n"
"  quality (int): Controls the compression-speed vs compression-\n"
"    density tradeoff. The higher the quality, the slower the compression.\n"
"    Must be in [0 .. 11]. Defaults to 11.\n"
"  lgwin (int): Base 2 logarithm of the sliding window size.\n"
"    Must be in [10 .. 24]. Defaults to 22.\n"
"  lgblock (int): Base 2 logarithm of the maximum input block size.\n"
"    Must be 0 or in [16 .. 24]. If set to 0, the value will be set based\n"
"    on the quality. Defaults to 0.\n"
"  dictionary (bytes or PreparedDictionary): Raw LZ77 prefix dictionary.\n"
"    Supply the original bytes when decompressing. None or empty bytes\n"
"    disable it. Qualities 0 and 1 validate but ignore the dictionary.\n"
"\n"
"Raises:\n"
"  TypeError: If the dictionary type is invalid.\n"
"  ValueError: If the dictionary is too large.\n"
"  brotli.error: If encoder configuration fails or __init__() is called\n"
"    after processing starts or a non-empty dictionary is supplied.\n");
PyDoc_STRVAR(brotli_Compressor_process_doc,
"Process 'data' for compression, returning a bytes-object that contains\n"
"compressed output data. This data should be concatenated to the output\n"
"produced by any preceding calls to the 'process()' or 'flush()' methods.\n"
"Some or all of the input may be kept in internal buffers for later\n"
"processing, and the compressed output data may be empty until enough input\n"
"has been accumulated.\n"
"\n"
"Signature:\n"
"  process(data) -> bytes\n"
"\n"
"Args:\n"
"  data (bytes): The input data;\n"
"                MUST provide C-contiguous one-dimensional bytes view.\n"
"\n"
"Returns:\n"
"  The compressed output data (bytes)\n"
"\n"
"Raises:\n"
"  brotli.error: If compression fails\n");
PyDoc_STRVAR(brotli_Compressor_flush_doc,
"Process all pending input, returning a bytes-object containing the remaining\n"
"compressed data. This data should be concatenated to the output produced by\n"
"any preceding calls to the 'process()' or 'flush()' methods.\n"
"\n"
"Signature:\n"
"  flush() -> bytes\n"
"\n"
"Returns:\n"
"  The compressed output data (bytes)\n"
"\n"
"Raises:\n"
"  brotli.error: If compression fails\n");
PyDoc_STRVAR(brotli_Compressor_finish_doc,
"Process all pending input and complete all compression, returning\n"
"a 'bytes'-object containing the remaining compressed data. This data\n"
"should be concatenated to the output produced by any preceding calls\n"
"to the 'process()' or 'flush()' methods.\n"
"After calling 'finish()', the 'process()' and 'flush()' methods\n"
"cannot be called again, and a new \"Compressor\" object should be created.\n"
"\n"
"Signature:\n"
"  finish() -> bytes\n"
"\n"
"Returns:\n"
"  The compressed output data (bytes)\n"
"\n"
"Raises:\n"
"  brotli.error: If compression fails\n");
PyDoc_STRVAR(brotli_Decompressor_doc,
"Decompress a byte string. Create a new decompressor for each stream.\n"
"Invalid arguments to __init__() leave the previous settings unchanged.\n"
"\n"
"Signature:\n"
"  Decompressor(*, dictionary=None)\n"
"\n"
"Args:\n"
"  dictionary (bytes): Raw LZ77 prefix dictionary used for compression.\n"
"    A different dictionary may produce incorrect output without an error.\n"
"\n"
"Raises:\n"
"  TypeError: If the dictionary type is invalid.\n"
"  ValueError: If the dictionary is too large.\n"
"  brotli.error: If decoder configuration fails or __init__() is called\n"
"    after processing starts or a non-empty dictionary is supplied.\n");
PyDoc_STRVAR(brotli_Decompressor_process_doc,
"Process 'data' for decompression, returning a bytes-object that contains \n"
"decompressed output data. This data should be concatenated to the output\n"
"produced by any preceding calls to the 'process()' method.\n"
"Some or all of the input may be kept in internal buffers for later\n"
"processing, and the decompressed output data may be empty until enough input\n"
"has been accumulated.\n"
"\n"
"Signature:\n"
"  process(data, output_buffer_limit=int) -> bytes\n"
"\n"
"Args:\n"
"  data (bytes): The input data;\n"
"                MUST provide C-contiguous one-dimensional bytes view.\n"
"  output_buffer_limit (int): The maximum size of the output buffer.\n"
"                If set, the output buffer will not grow once its size\n"
"                equal or exceeding that value. If the limit is reached,\n"
"                further calls to process (potentially with empty input) will\n"
"                continue to yield more data. Following 'process()' must only\n"
"                be called with empty input until 'can_accept_more_data()'\n"
"                once returns True.\n"
"\n"
"Returns:\n"
"  The decompressed output data (bytes)\n"
"\n"
"Raises:\n"
"  brotli.error: If decompression fails\n");
PyDoc_STRVAR(brotli_Decompressor_is_finished_doc,
"Checks if decoder instance reached the final state.\n"
"\n"
"Signature:\n"
"  is_finished() -> bool\n"
"\n"
"Returns:\n"
"  True  if the decoder is in a state where it reached the end of the input\n"
"        and produced all of the output\n"
"  False otherwise\n");
PyDoc_STRVAR(brotli_Decompressor_can_accept_more_data_doc,
"Checks if the decoder instance can accept more compressed data.\n"
"If the 'process()' method on this instance of decompressor was never\n"
"called with 'output_buffer_limit', this method will always return True.\n"
"\n"
"Signature:"
"  can_accept_more_data() -> bool\n"
"\n"
"Returns:\n"
"  True  if the decoder is ready to accept more compressed data via\n"
"        'process()'\n"
"  False if the decoder needs to output some data via 'process(b'')'\n"
"        before being provided any more compressed data\n");
PyDoc_STRVAR(brotli_decompress__doc__,
"Decompress a compressed byte string.\n"
"\n"
"Signature:\n"
"  decompress(string, *, dictionary=None) -> bytes\n"
"\n"
"Args:\n"
"  string (bytes): The input data;\n"
"                  MUST provide C-contiguous one-dimensional bytes view.\n"
"  dictionary (bytes): Raw LZ77 prefix dictionary used for compression.\n"
"    A different dictionary may produce incorrect output without an error.\n"
"\n"
"Returns:\n"
"  The decompressed byte string.\n"
"\n"
"Raises:\n"
"  TypeError: If the dictionary type is invalid.\n"
"  ValueError: If the dictionary is too large.\n"
"  brotli.error: If decompressor fails.\n");
PyDoc_STRVAR(brotli_doc,
"Implementation module for the Brotli library.");
/* clang-format on */

static void set_brotli_exception(PyObject* t, const char* msg) {
  PyObject* error = NULL;
  PyObject* module = NULL;
  assert(t != NULL);
  assert(PyType_Check(t));
  module = PyObject_GetAttrString(t, kModuleAttr);
  if (!module) return; /* AttributeError raised. */
  error = PyObject_GetAttrString(module, kErrorAttr);
  Py_DECREF(module);
  if (error == NULL) return; /* AttributeError raised. */
  PyErr_SetString(error, msg);
  Py_DECREF(error);
}

static void set_brotli_exception_from_module(PyObject* m, const char* msg) {
  PyObject* error = NULL;
  assert(m != NULL);
  assert(PyModule_Check(m));
  error = PyObject_GetAttrString(m, kErrorAttr);
  if (error == NULL) return; /* AttributeError raised. */
  PyErr_SetString(error, msg);
  Py_DECREF(error);
}

/*
   Checks if the `object` provides a C-bytes buffer view.
   Returns non-zero on success.
   Returns zero and sets an exception on failure.
 */
static int get_data_view(PyObject* object, Py_buffer* view) {
  /* PyBUF_SIMPLE means: no shape, no strides, no sub-offsets. */
  if (PyObject_GetBuffer(object, view, PyBUF_SIMPLE) != 0) goto error;
  if (view->len == 0) return 1;
  /* https://docs.python.org/3/c-api/buffer.html:
     If shape is NULL as a result of a PyBUF_SIMPLE or a PyBUF_WRITABLE request,
    the consumer must disregard itemsize and assume itemsize == 1.*/
  if (((view->ndim == 0) || (view->ndim == 1)) && (view->shape == NULL) &&
      (view->strides == NULL)) {
    return 1;
  } else {
    PyBuffer_Release(view);
  }
error:
  PyErr_SetString(PyExc_TypeError, kInvalidBufferError);
  return 0;
}

/* --- Buffer --- */

typedef struct {
  size_t size;
  void* next; /* Block* */
  uint8_t payload[16];
} Block;

typedef struct {
  Block* head;
  Block* tail;
  size_t avail_out;
  uint8_t* next_out;
  size_t num_blocks;
  uint64_t total_allocated;
} Buffer;

static void Buffer_Init(Buffer* buffer) {
  buffer->head = NULL;
  buffer->tail = NULL;
  buffer->avail_out = 0;
  buffer->next_out = NULL;
  buffer->num_blocks = 0;
  buffer->total_allocated = 0;
}

/*
   Grow the buffer.

   Return 0 on success.
   Return -1 on failure, but do NOT raise an exception.
*/
static int Buffer_Grow(Buffer* buffer) {
  size_t log_size = buffer->num_blocks + 15;
  size_t size = 1 << (log_size > 24 ? 24 : log_size);
  size_t payload_size = size - offsetof(Block, payload);
  Block* block = NULL;

  assert(buffer->avail_out == 0);

  if (buffer->total_allocated >= PY_SSIZE_T_MAX - payload_size) return -1;

  assert(size > sizeof(Block));
  block = (Block*)malloc(size);
  if (block == NULL) return -1;
  block->size = payload_size;
  block->next = NULL;
  if (buffer->head == NULL) {
    buffer->head = block;
  } else {
    buffer->tail->next = block;
  }
  buffer->tail = block;
  buffer->next_out = block->payload;
  buffer->avail_out = payload_size;
  buffer->total_allocated += payload_size;
  buffer->num_blocks++;
  return 0;
}

static void Buffer_Cleanup(Buffer* buffer) {
  Block* block = NULL;
  if (buffer->head == NULL) return;
  block = buffer->head;
  buffer->head = NULL;
  while (block != NULL) {
    Block* next = block->next;
    block->next = NULL;
    free(block);
    block = next;
  }
}

/*
   Finish the buffer.

   Return a bytes object on success.
   Return NULL on OOM, but do NOT raise an exception.
*/
static PyObject* Buffer_Finish(Buffer* buffer) {
  uint64_t out_size = buffer->total_allocated - buffer->avail_out;
  Py_ssize_t len = (Py_ssize_t)out_size;
  PyObject* result = NULL;
  uint8_t* out = NULL;
  Py_ssize_t pos = 0;
  Block* block = NULL;
  size_t tail_len = 0;

  if ((uint64_t)len != out_size) {
    return NULL;
  }

  result = PyBytes_FromStringAndSize(NULL, len);
  if (result == NULL) {
    PyErr_Clear(); /* OOM exception will be raised by callers. */
    return NULL;
  }
  if (len == 0) return result;

  out = (uint8_t*)PyBytes_AS_STRING(result);
  block = buffer->head;
  while (block != buffer->tail) {
    memcpy(out + pos, block->payload, block->size);
    pos += block->size;
    block = block->next;
  }
  tail_len = block->size - buffer->avail_out;
  if (tail_len > 0) {
    memcpy(out + pos, block->payload, tail_len);
  }
  return result;
}

/* --- Raw LZ77 dictionaries --- */

/* Older decoders store the total size in a signed int. On 32-bit systems
   the native raw dictionary limit is smaller still. */
static const Py_ssize_t kMaxDictionarySize =
    sizeof(size_t) == 4 ? (1 << 27) : INT32_MAX;

static int check_dictionary_size(PyObject* data) {
  if (PyBytes_GET_SIZE(data) <= kMaxDictionarySize) return 1;
  PyErr_Format(PyExc_ValueError, "dictionary exceeds %zd bytes",
               kMaxDictionarySize);
  return 0;
}

/* PyArg converter. NULL denotes no dictionary, otherwise borrow the bytes. */
static int parse_dictionary(PyObject* data, void* result) {
  if (data != Py_None && !PyBytes_Check(data)) {
    PyErr_SetString(PyExc_TypeError, "dictionary must be bytes or None");
    return 0;
  }
  if (data != Py_None && !check_dictionary_size(data)) return 0;
  *(PyObject**)result =
      (data == Py_None || PyBytes_GET_SIZE(data) == 0) ? NULL : data;
  return 1;
}

/* A bytes subclass can hold references back to the stream. Keep only its
   bytes so that the stream cannot participate in a reference cycle. */
static PyObject* retain_dictionary(PyObject* data) {
  if (PyBytes_CheckExact(data)) return Py_NewRef(data);
  return PyBytes_FromStringAndSize(PyBytes_AS_STRING(data),
                                   PyBytes_GET_SIZE(data));
}

static BrotliEncoderPreparedDictionary* prepare_dictionary(PyObject* data) {
  const uint8_t* bytes = (const uint8_t*)PyBytes_AS_STRING(data);
  size_t size = (size_t)PyBytes_GET_SIZE(data);
  BrotliEncoderPreparedDictionary* prepared;
  Py_BEGIN_ALLOW_THREADS;
  prepared =
      BrotliEncoderPrepareDictionary(BROTLI_SHARED_DICTIONARY_RAW, size, bytes,
                                     BROTLI_MAX_QUALITY, NULL, NULL, NULL);
  Py_END_ALLOW_THREADS;
  return prepared;
}

/* The caller must keep data alive until the decoder is destroyed. */
static int attach_decoder_dictionary(BrotliDecoderState* dec, PyObject* data) {
  return BrotliDecoderAttachDictionary(dec, BROTLI_SHARED_DICTIONARY_RAW,
                                       (size_t)PyBytes_GET_SIZE(data),
                                       (const uint8_t*)PyBytes_AS_STRING(data));
}

/* --- PreparedDictionary --- */

typedef struct {
  PyObject_HEAD BrotliEncoderPreparedDictionary* prepared;
  PyObject* data;
} PyBrotli_PreparedDictionary;

static void brotli_PreparedDictionary_dealloc(
    PyBrotli_PreparedDictionary* self) {
  PyTypeObject* type = Py_TYPE(self);
  if (self->prepared) BrotliEncoderDestroyPreparedDictionary(self->prepared);
  Py_XDECREF(self->data);
  type->tp_free((PyObject*)self);
  Py_DECREF(type);
}

/* Construct the entire object before publishing it. Encoders may share it
   without locking because neither the search tables nor the bytes change. */
static PyBrotli_PreparedDictionary* create_prepared_dictionary(
    PyTypeObject* type, PyObject* data) {
  PyBrotli_PreparedDictionary* self =
      (PyBrotli_PreparedDictionary*)type->tp_alloc(type, 0);
  if (!self) return NULL;
  self->data = retain_dictionary(data);
  if (!self->data) {
    Py_DECREF(self);
    return NULL;
  }
  /* The prepared dictionary borrows the original bytes. */
  self->prepared = prepare_dictionary(self->data);
  if (!self->prepared) {
    set_brotli_exception((PyObject*)type, kPrepareDictionaryError);
    Py_DECREF(self);
    return NULL;
  }
  return self;
}

static PyObject* brotli_PreparedDictionary_new(PyTypeObject* type,
                                               PyObject* args,
                                               PyObject* keywds) {
  static const char* kwlist[] = {"data", NULL};
  PyObject* data = NULL;
  if (!PyArg_ParseTupleAndKeywords(args, keywds, "O!:PreparedDictionary",
                                   (char**)kwlist, &PyBytes_Type, &data)) {
    return NULL;
  }
  if (PyBytes_GET_SIZE(data) == 0) {
    PyErr_SetString(PyExc_ValueError, "dictionary must not be empty");
    return NULL;
  }
  if (!check_dictionary_size(data)) return NULL;
  return (PyObject*)create_prepared_dictionary(type, data);
}

static PyType_Slot brotli_PreparedDictionary_slots[] = {
    {Py_tp_dealloc, (destructor)brotli_PreparedDictionary_dealloc},
    {Py_tp_doc, (void*)brotli_PreparedDictionary_doc},
    {Py_tp_new, brotli_PreparedDictionary_new},
    {0, 0},
};

static PyType_Spec brotli_PreparedDictionary_spec = {
    "brotli.PreparedDictionary", sizeof(PyBrotli_PreparedDictionary), 0,
    Py_TPFLAGS_DEFAULT, brotli_PreparedDictionary_slots};

/* Qualities 0 and 1 never consult the dictionary. Validate the argument
   even when the encoder does not need the lookup tables. */
static int get_encoder_dictionary(PyObject* self_type, PyObject* dictionary,
                                  int quality,
                                  PyBrotli_PreparedDictionary** result) {
  PyObject* module = PyObject_GetAttrString(self_type, kModuleAttr);
  BrotliModuleState* state;
  int ok = 0;
  if (!module) return 0;
  if (!PyModule_Check(module) || PyModule_GetDef(module) != &brotli_module) {
    PyErr_SetString(PyExc_TypeError, "invalid Brotli module");
    Py_DECREF(module);
    return 0;
  }
  state = (BrotliModuleState*)PyModule_GetState(module);
  if (!state || !state->prepared_type) {
    PyErr_SetString(PyExc_RuntimeError, "Brotli module is not initialized");
  } else if (PyBytes_Check(dictionary)) {
    ok = check_dictionary_size(dictionary);
    if (ok && quality > 1) {
      *result = create_prepared_dictionary(state->prepared_type, dictionary);
      ok = *result != NULL;
    }
  } else if (Py_IS_TYPE(dictionary, state->prepared_type)) {
    if (quality > 1) {
      *result = (PyBrotli_PreparedDictionary*)Py_NewRef(dictionary);
    }
    ok = 1;
  } else {
    PyErr_SetString(PyExc_TypeError,
                    "dictionary must be bytes, PreparedDictionary or None");
  }
  Py_DECREF(module);
  return ok;
}

/* --- Stream access --- */

/* A fresh stream is usable with the default settings, even for subclasses
   that omit the base __init__. Only a fresh stream can be configured. */
typedef enum {
  STREAM_FAILED = 0,
  STREAM_FRESH,
  STREAM_ACTIVE, /* Dictionary supplied or processing started. */
  STREAM_BUSY
} StreamState;

/* Reserve the stream before parsing arguments, which can call Python code.
   Dictionary preparation may then release the GIL. */
static int begin_init(PyObject* self, StreamState* state,
                      const char* unhealthy, const char* concurrent) {
  StreamState previous;
  const char* error = kReinitError;
  BROTLI_CRITICAL_START;
  previous = *state;
  if (previous == STREAM_FRESH) *state = STREAM_BUSY;
  BROTLI_CRITICAL_END;
  if (previous == STREAM_FRESH) return 1;
  if (previous == STREAM_BUSY) error = concurrent;
  if (previous == STREAM_FAILED) error = unhealthy;
  set_brotli_exception((PyObject*)Py_TYPE(self), error);
  return 0;
}

/* Return the previous state so read-only queries can restore it. */
static StreamState stream_enter(PyObject* self, StreamState* state,
                                const char* unhealthy, const char* concurrent) {
  StreamState previous;
  BROTLI_CRITICAL_START;
  previous = *state;
  if (previous == STREAM_FRESH || previous == STREAM_ACTIVE) {
    *state = STREAM_BUSY;
  }
  BROTLI_CRITICAL_END;
  if (previous == STREAM_BUSY || previous == STREAM_FAILED) {
    set_brotli_exception((PyObject*)Py_TYPE(self),
                         previous == STREAM_BUSY ? concurrent : unhealthy);
    return STREAM_FAILED;
  }
  return previous;
}

static void stream_leave(PyObject* self, StreamState* state, StreamState next) {
  BROTLI_CRITICAL_START;
  assert(*state == STREAM_BUSY);
  *state = next;
  BROTLI_CRITICAL_END;
}

/* --- Compressor --- */

typedef struct {
  PyObject_HEAD BrotliEncoderState* enc;
  PyBrotli_PreparedDictionary* dictionary;
  StreamState state;
} PyBrotli_Compressor;

static PyObject* brotli_Compressor_new(PyTypeObject* type, PyObject* args,
                                       PyObject* keywds) {
  PyBrotli_Compressor* self = (PyBrotli_Compressor*)type->tp_alloc(type, 0);
  if (!self) return NULL;
  self->enc = BrotliEncoderCreateInstance(0, 0, 0);
  if (!self->enc) {
    set_brotli_exception((PyObject*)type, kCompressCreateError);
    Py_DECREF(self);
    return NULL;
  }
  self->state = STREAM_FRESH;
  return (PyObject*)self;
}

static int brotli_Compressor_init(PyBrotli_Compressor* self, PyObject* args,
                                  PyObject* keywds) {
  static const char* kwlist[] = {"mode",    "quality",    "lgwin",
                                 "lgblock", "dictionary", NULL};

  PyObject* self_type = (PyObject*)Py_TYPE((PyObject*)self);
  PyObject* dictionary = Py_None;
  unsigned char mode = BROTLI_DEFAULT_MODE;
  unsigned char quality = BROTLI_DEFAULT_QUALITY;
  unsigned char lgwin = BROTLI_DEFAULT_WINDOW;
  unsigned char lgblock = 0;
  int has_dictionary;

  if (!begin_init((PyObject*)self, &self->state, kCompressUnhealthyError,
                  kCompressConcurrentError)) {
    return -1;
  }
  if (!PyArg_ParseTupleAndKeywords(args, keywds, "|bbbb$O:Compressor",
                                   (char**)kwlist, &mode, &quality, &lgwin,
                                   &lgblock, &dictionary)) {
    goto invalid;
  }
  if (mode > 2) {
    set_brotli_exception(self_type, kInvalidModeError);
    goto invalid;
  }
  if (quality > 11) {
    set_brotli_exception(self_type, kInvalidQualityError);
    goto invalid;
  }
  if (lgwin < 10 || lgwin > 24) {
    set_brotli_exception(self_type, kInvalidLgwinError);
    goto invalid;
  }
  if (lgblock != 0 && (lgblock < 16 || lgblock > 24)) {
    set_brotli_exception(self_type, kInvalidLgblockError);
    goto invalid;
  }

  has_dictionary = dictionary != Py_None &&
                   (!PyBytes_Check(dictionary) || PyBytes_GET_SIZE(dictionary));
  if (has_dictionary && !get_encoder_dictionary(self_type, dictionary, quality,
                                                &self->dictionary)) {
    goto invalid;
  }

  BrotliEncoderSetParameter(self->enc, BROTLI_PARAM_MODE, (uint32_t)mode);
  BrotliEncoderSetParameter(self->enc, BROTLI_PARAM_QUALITY, (uint32_t)quality);
  BrotliEncoderSetParameter(self->enc, BROTLI_PARAM_LGWIN, (uint32_t)lgwin);
  BrotliEncoderSetParameter(self->enc, BROTLI_PARAM_LGBLOCK, (uint32_t)lgblock);
  if (self->dictionary && !BrotliEncoderAttachPreparedDictionary(
                              self->enc, self->dictionary->prepared)) {
    set_brotli_exception(self_type, kAttachDictionaryError);
    stream_leave((PyObject*)self, &self->state, STREAM_FAILED);
    return -1;
  }
  stream_leave((PyObject*)self, &self->state,
               has_dictionary ? STREAM_ACTIVE : STREAM_FRESH);
  return 0;

invalid:
  /* No native parameters have changed. */
  stream_leave((PyObject*)self, &self->state, STREAM_FRESH);
  return -1;
}

static void brotli_Compressor_dealloc(PyBrotli_Compressor* self) {
  PyTypeObject* type = Py_TYPE(self);
  if (self->enc) BrotliEncoderDestroyInstance(self->enc);
  Py_XDECREF(self->dictionary);
  type->tp_free((PyObject*)self);
  Py_DECREF(type);
}

static int brotli_compressor_enter(PyBrotli_Compressor* self) {
  return stream_enter((PyObject*)self, &self->state, kCompressUnhealthyError,
                      kCompressConcurrentError) != STREAM_FAILED;
}

static void brotli_compressor_leave(PyBrotli_Compressor* self, PyObject* ret) {
  stream_leave((PyObject*)self, &self->state,
               ret ? STREAM_ACTIVE : STREAM_FAILED);
}

/*
   Compress "utility knife" used for process / flush / finish.

   Continues processing until all input is consumed.
   Might return NULL on OOM or internal encoder error.
 */
static PyObject* compress_stream(PyBrotli_Compressor* self,
                                 BrotliEncoderOperation op, uint8_t* input,
                                 size_t input_length) {
  PyObject* self_type = (PyObject*)Py_TYPE((PyObject*)self);
  size_t available_in = input_length;
  const uint8_t* next_in = input;
  Buffer buffer;
  PyObject* ret = NULL;
  int oom = 0;
  BROTLI_BOOL ok = BROTLI_FALSE;
  BrotliEncoderState* enc = self->enc;
  /* Callers must ensure mutually exclusive access to the encoder. */
  assert(self->state == STREAM_BUSY);

  Buffer_Init(&buffer);
  if (Buffer_Grow(&buffer) < 0) {
    oom = 1;
    goto error;
  }

  Py_BEGIN_ALLOW_THREADS;
  while (1) {
    ok = BrotliEncoderCompressStream(enc, op, &available_in, &next_in,
                                     &buffer.avail_out, &buffer.next_out, NULL);
    if (!ok) break;

    if ((available_in > 0) || BrotliEncoderHasMoreOutput(enc)) {
      if (buffer.avail_out == 0) {
        if (Buffer_Grow(&buffer) < 0) {
          oom = 1;
          break;
        }
      }
      continue;
    }
    break;
  }
  Py_END_ALLOW_THREADS;

  if (oom) goto error;
  if (ok) {
    ret = Buffer_Finish(&buffer);
    if (ret == NULL) oom = 1;
  } else { /* Not ok */
    set_brotli_exception(self_type, kCompressError);
  }

error:
  if (oom) {
    PyErr_SetString(PyExc_MemoryError, kOomError);
    assert(ret == NULL);
  }
  Buffer_Cleanup(&buffer);
  assert(!PyErr_Occurred() || ret == NULL);
  return ret;
}

static PyObject* brotli_Compressor_process(PyBrotli_Compressor* self,
                                           PyObject* args) {
  PyObject* ret = NULL;
  PyObject* input_object = NULL;
  Py_buffer input;
  int ok = 1;

  if (!brotli_compressor_enter(self)) return NULL;

  if (!PyArg_ParseTuple(args, "O:process", &input_object)) {
    ok = 0;
  }
  if (ok && !get_data_view(input_object, &input)) {
    ok = 0;
  }
  if (!ok) {
    brotli_compressor_leave(self, NULL);
    return NULL;
  }

  ret = compress_stream(self, BROTLI_OPERATION_PROCESS, (uint8_t*)input.buf,
                        input.len);
  PyBuffer_Release(&input);
  brotli_compressor_leave(self, ret);

  return ret;
}

static PyObject* brotli_Compressor_flush(PyBrotli_Compressor* self) {
  PyObject* ret = NULL;

  if (!brotli_compressor_enter(self)) return NULL;
  ret = compress_stream(self, BROTLI_OPERATION_FLUSH, NULL, 0);
  brotli_compressor_leave(self, ret);

  return ret;
}

static PyObject* brotli_Compressor_finish(PyBrotli_Compressor* self) {
  PyObject* ret = NULL;

  if (!brotli_compressor_enter(self)) return NULL;
  ret = compress_stream(self, BROTLI_OPERATION_FINISH, NULL, 0);
  if (ret != NULL) {
    assert(BrotliEncoderIsFinished(self->enc));
  }
  brotli_compressor_leave(self, ret);
  return ret;
}

/* --- Decompressor --- */

typedef struct {
  PyObject_HEAD BrotliDecoderState* dec;
  PyObject* dictionary;
  uint8_t* unconsumed_data;
  size_t unconsumed_data_length;
  StreamState state;
} PyBrotli_Decompressor;

static PyObject* brotli_Decompressor_new(PyTypeObject* type, PyObject* args,
                                         PyObject* keywds) {
  PyBrotli_Decompressor* self = (PyBrotli_Decompressor*)type->tp_alloc(type, 0);
  if (!self) return NULL;
  self->dec = BrotliDecoderCreateInstance(0, 0, 0);
  if (!self->dec) {
    set_brotli_exception((PyObject*)type, kDecompressCreateError);
    Py_DECREF(self);
    return NULL;
  }
  self->state = STREAM_FRESH;
  return (PyObject*)self;
}

static int brotli_Decompressor_init(PyBrotli_Decompressor* self, PyObject* args,
                                    PyObject* keywds) {
  static const char* kwlist[] = {"dictionary", NULL};
  PyObject* dictionary = NULL;

  if (!begin_init((PyObject*)self, &self->state, kDecompressUnhealthyError,
                  kDecompressConcurrentError)) {
    return -1;
  }
  if (!PyArg_ParseTupleAndKeywords(args, keywds, "|$O&:Decompressor",
                                   (char**)kwlist, parse_dictionary,
                                   &dictionary)) {
    goto invalid;
  }
  if (dictionary) {
    self->dictionary = retain_dictionary(dictionary);
    if (!self->dictionary) goto invalid;
    if (!attach_decoder_dictionary(self->dec, self->dictionary)) {
      set_brotli_exception((PyObject*)Py_TYPE(self), kAttachDictionaryError);
      stream_leave((PyObject*)self, &self->state, STREAM_FAILED);
      return -1;
    }
  }
  stream_leave((PyObject*)self, &self->state,
               dictionary ? STREAM_ACTIVE : STREAM_FRESH);
  return 0;

invalid:
  stream_leave((PyObject*)self, &self->state, STREAM_FRESH);
  return -1;
}

static StreamState brotli_decompressor_enter(PyBrotli_Decompressor* self) {
  return stream_enter((PyObject*)self, &self->state, kDecompressUnhealthyError,
                      kDecompressConcurrentError);
}

static void brotli_Decompressor_dealloc(PyBrotli_Decompressor* self) {
  PyTypeObject* type = Py_TYPE(self);
  if (self->dec) BrotliDecoderDestroyInstance(self->dec);
  Py_XDECREF(self->dictionary);
  if (self->unconsumed_data) {
    free(self->unconsumed_data);
    self->unconsumed_data = NULL;
  }
  type->tp_free((PyObject*)self);
  Py_DECREF(type);
}

static PyObject* brotli_Decompressor_process(PyBrotli_Decompressor* self,
                                             PyObject* args, PyObject* keywds) {
  static const char* kwlist[] = {"", "output_buffer_limit", NULL};

  PyObject* self_type = (PyObject*)Py_TYPE((PyObject*)self);
  PyObject* ret = NULL;
  PyObject* input_object = NULL;
  Py_buffer input;
  Py_ssize_t output_buffer_limit = PY_SSIZE_T_MAX;
  const uint8_t* next_in = NULL;
  size_t avail_in = 0;
  BrotliDecoderResult result = BROTLI_DECODER_RESULT_ERROR;
  Buffer buffer;
  uint8_t* new_tail = NULL;
  size_t new_tail_length = 0;
  int oom = 0;
  int ok = 1;

  if (brotli_decompressor_enter(self) == STREAM_FAILED) return NULL;

  if (!PyArg_ParseTupleAndKeywords(args, keywds, "O|n:process", (char**)kwlist,
                                   &input_object, &output_buffer_limit)) {
    ok = 0;
  }
  if (ok && !get_data_view(input_object, &input)) {
    ok = 0;
  }
  if (!ok) {
    stream_leave((PyObject*)self, &self->state, STREAM_FAILED);
    return NULL;
  }

  Buffer_Init(&buffer);

  if (self->unconsumed_data_length > 0) {
    if (input.len > 0) {
      set_brotli_exception(self_type, kDecompressSinkError);
      goto finally;
    }
    next_in = self->unconsumed_data;
    avail_in = self->unconsumed_data_length;
  } else {
    next_in = (uint8_t*)input.buf;
    avail_in = input.len;
  }

  /* While not guaranteed, we expect that some output will be produced. */
  if (Buffer_Grow(&buffer) < 0) {
    oom = 1;
    goto finally;
  }

  Py_BEGIN_ALLOW_THREADS;
  while (1) {
    result = BrotliDecoderDecompressStream(self->dec, &avail_in, &next_in,
                                           &buffer.avail_out, &buffer.next_out,
                                           NULL);

    if (result == BROTLI_DECODER_RESULT_NEEDS_MORE_OUTPUT) {
      assert(buffer.avail_out == 0);
      /* All allocated is used -> reached the output length limit. */
      if (buffer.total_allocated >= (uint64_t)output_buffer_limit) break;
      if (Buffer_Grow(&buffer) < 0) {
        oom = 1;
        break;
      }
      continue;
    }
    break;
  }
  Py_END_ALLOW_THREADS;

  if (oom) {
    goto finally;
  } else if (result == BROTLI_DECODER_RESULT_ERROR) {
    set_brotli_exception(self_type, kDecompressError);
    goto finally;
  }

  /* Here result is either SUCCESS / NEEDS_MORE_INPUT / NEEDS_MORE_OUTPUT (if
     `output_buffer_limit` was reached). */

  if (avail_in > 0) {
    new_tail = malloc(avail_in);
    if (new_tail == NULL) {
      oom = 1;
      goto finally;
    }
    memcpy(new_tail, next_in, avail_in);
    new_tail_length = avail_in;
  }

  if ((result == BROTLI_DECODER_RESULT_SUCCESS) && (avail_in > 0)) {
    /* TODO(eustas): Add API to ignore / fetch unused "tail"? */
    set_brotli_exception(self_type, kDecompressError);
    goto finally;
  }

  ret = Buffer_Finish(&buffer);
  if (ret == NULL) oom = 1;

finally:
  if (oom) {
    PyErr_SetString(PyExc_MemoryError, kOomError);
    assert(ret == NULL);
  }
  PyBuffer_Release(&input);
  Buffer_Cleanup(&buffer);
  if (self->unconsumed_data) {
    free(self->unconsumed_data);
    self->unconsumed_data = NULL;
  }
  self->unconsumed_data = new_tail;
  self->unconsumed_data_length = new_tail_length;
  assert(!PyErr_Occurred() || ret == NULL);
  stream_leave((PyObject*)self, &self->state,
               ret ? STREAM_ACTIVE : STREAM_FAILED);

  return ret;
}

static PyObject* brotli_Decompressor_is_finished(PyBrotli_Decompressor* self) {
  int result;
  StreamState previous = brotli_decompressor_enter(self);
  if (previous == STREAM_FAILED) return NULL;
  result = BrotliDecoderIsFinished(self->dec);
  stream_leave((PyObject*)self, &self->state, previous);
  if (result) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
}

static PyObject* brotli_Decompressor_can_accept_more_data(
    PyBrotli_Decompressor* self) {
  int result;
  StreamState previous = brotli_decompressor_enter(self);
  if (previous == STREAM_FAILED) return NULL;
  result = (self->unconsumed_data_length > 0);
  stream_leave((PyObject*)self, &self->state, previous);
  if (result) {
    Py_RETURN_FALSE;
  } else {
    Py_RETURN_TRUE;
  }
}

/* --- Module functions --- */

static PyObject* brotli_decompress(PyObject* m, PyObject* args,
                                   PyObject* keywds) {
  static const char* kwlist[] = {"string", "dictionary", NULL};
  PyObject* dictionary = NULL;

  BrotliDecoderState* state = NULL;
  BrotliDecoderResult result = BROTLI_DECODER_RESULT_ERROR;
  const uint8_t* next_in = NULL;
  size_t available_in = 0;
  Buffer buffer;
  PyObject* ret = NULL;
  PyObject* input_object = NULL;
  Py_buffer input;
  int oom = 0;

  if (!PyArg_ParseTupleAndKeywords(args, keywds, "O|$O&:decompress",
                                   (char**)kwlist, &input_object,
                                   parse_dictionary, &dictionary)) {
    return NULL;
  }
  if (!get_data_view(input_object, &input)) {
    return NULL;
  }

  Buffer_Init(&buffer);

  next_in = (uint8_t*)input.buf;
  available_in = input.len;

  state = BrotliDecoderCreateInstance(0, 0, 0);
  if (state == NULL) {
    oom = 1;
    goto finally;
  }
  if (dictionary && !attach_decoder_dictionary(state, dictionary)) {
    set_brotli_exception_from_module(m, kAttachDictionaryError);
    goto finally;
  }

  if (Buffer_Grow(&buffer) < 0) {
    oom = 1;
    goto finally;
  }

  Py_BEGIN_ALLOW_THREADS;
  while (1) {
    result = BrotliDecoderDecompressStream(
        state, &available_in, &next_in, &buffer.avail_out, &buffer.next_out, 0);
    if (result == BROTLI_DECODER_RESULT_NEEDS_MORE_OUTPUT) {
      assert(buffer.avail_out == 0);
      if (Buffer_Grow(&buffer) < 0) {
        oom = 1;
        break;
      }
      continue;
    }
    break;
  }
  Py_END_ALLOW_THREADS;

  if (oom) {
    goto finally;
  } else if (result != BROTLI_DECODER_RESULT_SUCCESS || available_in > 0) {
    set_brotli_exception_from_module(m, kDecompressError);
    goto finally;
  }

  ret = Buffer_Finish(&buffer);
  if (ret == NULL) oom = 1;

finally:
  if (oom) PyErr_SetString(PyExc_MemoryError, kOomError);
  PyBuffer_Release(&input);
  Buffer_Cleanup(&buffer);
  if (state) BrotliDecoderDestroyInstance(state);
  return ret;
}

/* Module definition */

static PyMethodDef brotli_Compressor_methods[] = {
    {"process", (PyCFunction)brotli_Compressor_process, METH_VARARGS,
     brotli_Compressor_process_doc},
    {"flush", (PyCFunction)brotli_Compressor_flush, METH_NOARGS,
     brotli_Compressor_flush_doc},
    {"finish", (PyCFunction)brotli_Compressor_finish, METH_NOARGS,
     brotli_Compressor_finish_doc},
    {NULL} /* Sentinel */
};

static PyType_Slot brotli_Compressor_slots[] = {
    {Py_tp_dealloc, (destructor)brotli_Compressor_dealloc},
    {Py_tp_doc, (void*)brotli_Compressor_doc},
    {Py_tp_methods, brotli_Compressor_methods},
    {Py_tp_init, (initproc)brotli_Compressor_init},
    {Py_tp_new, brotli_Compressor_new},
    {0, 0},
};

static PyType_Spec brotli_Compressor_spec = {
    "brotli.Compressor", sizeof(PyBrotli_Compressor), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, brotli_Compressor_slots};

static PyMethodDef brotli_Decompressor_methods[] = {
    {"process", (PyCFunction)brotli_Decompressor_process,
     METH_VARARGS | METH_KEYWORDS, brotli_Decompressor_process_doc},
    {"is_finished", (PyCFunction)brotli_Decompressor_is_finished, METH_NOARGS,
     brotli_Decompressor_is_finished_doc},
    {"can_accept_more_data",
     (PyCFunction)brotli_Decompressor_can_accept_more_data, METH_NOARGS,
     brotli_Decompressor_can_accept_more_data_doc},
    {NULL} /* Sentinel */
};

static PyType_Slot brotli_Decompressor_slots[] = {
    {Py_tp_dealloc, (destructor)brotli_Decompressor_dealloc},
    {Py_tp_doc, (void*)brotli_Decompressor_doc},
    {Py_tp_methods, brotli_Decompressor_methods},
    {Py_tp_init, (initproc)brotli_Decompressor_init},
    {Py_tp_new, brotli_Decompressor_new},
    {0, 0},
};

static PyType_Spec brotli_Decompressor_spec = {
    "brotli.Decompressor", sizeof(PyBrotli_Decompressor), 0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE, brotli_Decompressor_slots};

/* Emulates PyModule_AddObject */
static int RegisterObject(PyObject* mod, const char* name, PyObject* value) {
  assert(value != NULL);
  int ret = PyModule_AddObjectRef(mod, name, value);
  /* Emulates PyModule_AddObject, i.e. decrements the reference count on
     success. */
  if (ret == 0) Py_DECREF(value);
  return ret;
}

static int brotli_init_mod(PyObject* m) {
  BrotliModuleState* state = (BrotliModuleState*)PyModule_GetState(m);
  PyObject* prepared_type = NULL;
  PyObject* error_type = NULL;
  PyObject* compressor_type = NULL;
  PyObject* decompressor_type = NULL;
  assert(m != NULL);

  error_type = PyErr_NewExceptionWithDoc((char*)"brotli.error",
                                         brotli_error_doc, NULL, NULL);
  if (error_type == NULL) goto error;

  if (RegisterObject(m, kErrorAttr, error_type) < 0) goto error;
  error_type = NULL;

  prepared_type = PyType_FromSpec(&brotli_PreparedDictionary_spec);
  if (!prepared_type) goto error;
  state->prepared_type = (PyTypeObject*)prepared_type;
  if (PyObject_SetAttrString(prepared_type, kModuleAttr, m) < 0) goto error;
  if (PyModule_AddObjectRef(m, "PreparedDictionary", prepared_type) < 0) {
    goto error;
  }

  compressor_type = PyType_FromSpec(&brotli_Compressor_spec);
  decompressor_type = PyType_FromSpec(&brotli_Decompressor_spec);
  if (compressor_type == NULL) goto error;
  if (PyType_Ready((PyTypeObject*)compressor_type) < 0) goto error;
  if (PyObject_SetAttrString(compressor_type, kModuleAttr, m) < 0) goto error;
  if (RegisterObject(m, "Compressor", compressor_type) < 0) goto error;
  compressor_type = NULL;

  if (decompressor_type == NULL) goto error;
  if (PyType_Ready((PyTypeObject*)decompressor_type) < 0) goto error;
  if (PyObject_SetAttrString(decompressor_type, kModuleAttr, m) < 0) goto error;
  if (RegisterObject(m, "Decompressor", decompressor_type) < 0) goto error;
  decompressor_type = NULL;

  PyModule_AddIntConstant(m, "MODE_GENERIC", (int)BROTLI_MODE_GENERIC);
  PyModule_AddIntConstant(m, "MODE_TEXT", (int)BROTLI_MODE_TEXT);
  PyModule_AddIntConstant(m, "MODE_FONT", (int)BROTLI_MODE_FONT);

  char version[16]; /* 3 + 1 + 4 + 1 + 4 + 1 == 14 */
  uint32_t decoderVersion = BrotliDecoderVersion();
  snprintf(version, sizeof(version), "%d.%d.%d", decoderVersion >> 24,
           (decoderVersion >> 12) & 0xFFF, decoderVersion & 0xFFF);
  PyModule_AddStringConstant(m, "__version__", version);

  return 0;

error:
  if (error_type != NULL) {
    Py_DECREF(error_type);
    error_type = NULL;
  }
  if (compressor_type != NULL) {
    Py_DECREF(compressor_type);
    compressor_type = NULL;
  }
  if (decompressor_type != NULL) {
    Py_DECREF(decompressor_type);
    decompressor_type = NULL;
  }
  return -1;
}

static int brotli_traverse(PyObject* m, visitproc visit, void* arg) {
  BrotliModuleState* state = (BrotliModuleState*)PyModule_GetState(m);
  Py_VISIT(state->prepared_type);
  return 0;
}

static int brotli_clear(PyObject* m) {
  BrotliModuleState* state = (BrotliModuleState*)PyModule_GetState(m);
  Py_CLEAR(state->prepared_type);
  return 0;
}

static void brotli_free(void* m) { brotli_clear((PyObject*)m); }

static PyMethodDef brotli_methods[] = {
    {"decompress", (PyCFunction)brotli_decompress, METH_VARARGS | METH_KEYWORDS,
     brotli_decompress__doc__},
    {NULL, NULL, 0, NULL}};

static PyModuleDef_Slot brotli_mod_slots[] = {
    {Py_mod_exec, brotli_init_mod},
#ifdef Py_GIL_DISABLED
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#elif (PY_MAJOR_VERSION > 3) || (PY_MINOR_VERSION >= 12)
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
#endif
    {0, NULL}};

static struct PyModuleDef brotli_module = {
    PyModuleDef_HEAD_INIT,
    "_brotli",                 /* m_name */
    brotli_doc,                /* m_doc */
    sizeof(BrotliModuleState), /* m_size */
    brotli_methods,            /* m_methods */
    brotli_mod_slots,          /* m_slots */
    brotli_traverse,           /* m_traverse */
    brotli_clear,              /* m_clear */
    brotli_free                /* m_free */
};

PyMODINIT_FUNC PyInit__brotli(void) { return PyModuleDef_Init(&brotli_module); }
