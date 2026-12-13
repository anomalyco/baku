"""Byte-for-byte stdio relay for OpenCode. The harness owns the live fixture before/after."""

import os
import select
import socket
import sys

with socket.socket(socket.AF_UNIX) as sock:
    sock.connect("\0" + sys.argv[1])
    while True:
        readers = select.select([sock, 0], [], [])[0]
        if 0 in readers:
            data = os.read(0, 65536)
            if not data:
                break
            sock.sendall(data)
        if sock in readers:
            data = sock.recv(65536)
            if not data:
                break
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
