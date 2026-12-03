"""The trace converters on hand-made traces (python -m tests.test_prep)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from prep_msr import convert  # noqa: E402
from prep_spc import convert as convert_spc  # noqa: E402


def test_convert_by_hand():
    rows = [["1", "hm", "1", "Write", "8192", "8192", "1"],    # pages 2, 3       -> 0, 1
            ["2", "hm", "1", "Read", "0", "4096", "1"],       # read: ignored
            ["3", "hm", "1", "Write", "4096", "6000", "1"],   # bytes 4096..10095 -> pages 1, 2 -> 2, 0
            ["4", "hm", "1", "Write", "8192", "4096", "1"]]   # page 2            -> 0
    lpns, footprint = convert(rows)
    assert lpns.tolist() == [0, 1, 2, 0, 0]
    assert footprint == 3


def test_convert_spc_by_hand():
    # SPC rows: ASU, LBA (512-byte sectors), size (bytes), opcode, time
    rows = [["0", "16", "8192", "w", "0.0"],     # bytes 8192..16383 of ASU 0 -> pages (0,2) (0,3) -> 0, 1
            ["0", "0", "4096", "r", "0.1"],      # read: ignored
            ["1", "16", "512", "W", "0.2"],      # byte 8192 of ASU 1 -> page (1,2): another volume -> 2
            ["0", "23", "1024", "w", "0.3"],     # bytes 11776..12799 of ASU 0 -> pages (0,2) (0,3) -> 0, 1
            ["0", "7", "1024", "w", "0.4"]]      # bytes 3584..4607 -> pages (0,0) (0,1) -> 3, 4
    lpns, footprint = convert_spc(rows)
    assert lpns.tolist() == [0, 1, 2, 0, 1, 3, 4]
    assert footprint == 5
    lpns, footprint = convert_spc(rows, asu=1)   # one volume only
    assert lpns.tolist() == [0] and footprint == 1


if __name__ == "__main__":
    test_convert_by_hand()
    print("ok test_convert_by_hand")
    test_convert_spc_by_hand()
    print("ok test_convert_spc_by_hand")
