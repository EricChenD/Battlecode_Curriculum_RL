"""
4-byte message pack/unpack. Battlecode messages are a single 32-bit int.

Layout (little-endian bits):
    0-2   (3 bits): message type
    3-10  (8 bits): x coordinate    (fits 0-255 — map max is 60)
    11-18 (8 bits): y coordinate
    19-20 (2 bits): tower category  (0=paint, 1=money, 2=defense)
    21+          : spare

Their Java used tighter packing (6 bits/coord); 8 bits costs nothing in
Python (no bytecode budget) and gives room to spare.
"""

MSG_TOWER_LOCATION = 0
MSG_MOPPER_REQUEST = 1

TT_PAINT = 0
TT_MONEY = 1
TT_DEFENSE = 2


def encode_tower_location(x, y, tower_type_code):
    return (
        (MSG_TOWER_LOCATION & 0x7)
        | ((x & 0xFF) << 3)
        | ((y & 0xFF) << 11)
        | ((tower_type_code & 0x3) << 19)
    )


def encode_mopper_request(x, y):
    return (MSG_MOPPER_REQUEST & 0x7) | ((x & 0xFF) << 3) | ((y & 0xFF) << 11)


def decode(raw):
    msg_type = raw & 0x7
    x = (raw >> 3) & 0xFF
    y = (raw >> 11) & 0xFF
    tower_type_code = (raw >> 19) & 0x3
    return (msg_type, x, y, tower_type_code)


def tower_category_code(category):
    return {"paint": TT_PAINT, "money": TT_MONEY, "defense": TT_DEFENSE}.get(category, TT_PAINT)


def tower_category_from_code(code):
    return {TT_PAINT: "paint", TT_MONEY: "money", TT_DEFENSE: "defense"}.get(code, "paint")
