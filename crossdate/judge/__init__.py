"""Measure an unrolling on what people marked and checked by hand.

    python -m crossdate.judge UNROLLING --lines relative_windings.json --out result.json [--against OTHER | --table TURNS.npz]
                              [--beside places.npz] [--pieces pieces.npz]

The judge takes no part in making an unrolling, and none of its marks and pieces may be used to tune one. The team's generation 19 was
fitted with the marks of the counting lines and with the hand-checked pieces: where these favour anybody, it is generation 19.

marks     the team's counting lines: people marked every sheet along a line and numbered it
beside    places beside those marks, on the same sheets
pieces    the team's hand-checked sheet pieces: on a turn, or between two
fibres    a turn's number along papyrus fibres that a person traced by hand. It asks the numbers themselves, with a command of its own
axis      the scroll's axis and angles about it
locate    where the unrolling's turns lie at given points
sheets    which sheets lie around a place and how far off, by the crossings of the winding rays
turns     a corrected unrolling written as a table on top of the one it was made from
table     shares with their 95% range, and the text on the screen
published the organisers' unrollings of September and July 2026 as one folder per winding
sample_pieces  takes from the open spiral dataset what `pieces` needs
"""
