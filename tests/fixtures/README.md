# Test fixtures

## `encrypted.pdf`

A small (764 bytes) PDF protected with the standard security handler (`/Filter /Standard`,
`/V 2`, `/R 3`, RC4 with a 128-bit key). RC4 is used on purpose: `pypdf` reads it without the
optional `cryptography` package.

Verified properties (checked by `test_encrypted_fixture_really_is_encrypted` in
`tests/test_loaders.py`, which fails if the file is replaced by something else):

- `PdfReader(...).is_encrypted` is true.
- It has a non-empty user password: `reader.decrypt("")` returns `NOT_DECRYPTED`.
- Reading `reader.pages` raises `FileNotDecryptedError`. This is why the loader checks
  `is_encrypted` before it asks for the page count.

The file holds no real content. Valid and scanned PDFs are not checked in: they are built from
hand-written bytes by `tests/helpers.py`.
