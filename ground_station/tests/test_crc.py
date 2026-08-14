from ember_proto.crc import crc16_ccitt


def test_check_value():
    assert crc16_ccitt(b"123456789") == 0x29B1


def test_empty():
    assert crc16_ccitt(b"") == 0xFFFF


def test_incremental():
    whole = crc16_ccitt(b"123456789")
    partial = crc16_ccitt(b"6789", crc16_ccitt(b"12345"))
    assert partial == whole
