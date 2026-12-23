# SPDX-License-Identifier: Apache-2.0

"""Apply the forward-only, single-stream changes to an isolated Warp 1.12.0 tree."""
from pathlib import Path
import sys


def once(s, before, after):
    if s.count(before) != 1:
        raise ValueError(f"Unexpected Warp source near {before!r}")
    return s.replace(before, after)


def section(s, start, end, replacement):
    if s.count(start) != 1:
        raise ValueError(f"Missing or ambiguous section: {start}")
    a = s.index(start)
    b = s.index(end, a)
    return s[:a] + replacement + s[b:]


def prepare(root):
    if not (root.parent / "warp_lang-1.12.0.dist-info").is_dir():
        raise ValueError("Expected the pinned Warp 1.12.0 distribution")
    cu = root / "native/warp.cu"
    context = root / "_src/context.py"
    array = root / "native/array.h"

    # Reserve these changes for static graphs. Dynamic dispatch and forked
    # streams depend on graph operations that this build intentionally omits.
    s = section(cu.read_text(), "    // Usually uploading the graph explicitly is optional",
                "    if (graph_exec_ret)", "    // Upload lazily on the first static replay.\n")
    s = section(s, "            // Add a mem free node.",
                "            // we're done with this allocation",
                "            if (!check_cuda(cudaFreeAsync(ptr, capture_iter->second->stream)))\n"
                "                return;\n")
    s = section(s, "    // ensure that all forked streams are joined",
                "    // check if this graph has unfreed allocations",
                "    // Only the capture stream is in use.\n")

    # Keep the Python FFI consistent with the omitted native volume objects.
    c = section(context.read_text(), "            self.core.wp_volume_create_host.argtypes",
                "            # Texture functions", "            # NanoVDB disabled for this build.\n")
    c = once(c, '            ("wp_nanovdb_version", ctypes.c_char_p),\n', "")
    c = once(c, "version_ptr = self.core.wp_nanovdb_version()", "version_ptr = None")

    # Use left-to-right assignment instead of aggregate initialization
    # in both the native build and the JIT headers.
    a = once(array.read_text(), "slice_t slices[N] = { slice_args... };",
             "slice_t slices[N]; int filled = 0; ((slices[filled++] = slice_args), ...);")
    for path, body, prefix in [(cu, s, "//"), (context, c, "#"), (array, a, "//")]:
        path.write_text(f"{prefix} Modified for Zhenwu PPU in 2026 (single stream).\n" + body)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
