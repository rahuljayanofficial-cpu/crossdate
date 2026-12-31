"""Give every sheet that a winding ray crosses the number of its turn, all at once and exactly.

An unrolling fits a spiral to the scroll and reads off the numbers. If the fit is a sheet too far out in one place, every number outside of it is
wrong. Here the numbers come first. The rays have counted the sheets that they cross. Two neighbouring rays that meet the same sheet must
give it the same number. A hand-checked piece of papyrus is one sheet from end to end. Every such observation is an edge between two crossings and
says by how much their numbers differ, and every one may be wrong, at a price. The numbers with the lowest total price are found exactly, with a
proof that `exact.check` recomputes from the graph alone. The published numbers count only inside winding 57.5, where they are right.

    crossings   where the rays meet sheets, and what each ray counts from one to the next
    links       crossings of neighbouring rays on one sheet, found by a walk along the surface prediction m7
    pieces      crossings on one hand-checked piece of papyrus
    witness     what the second model v3 says: has a step missed a sheet? which crossings lie on one sheet?
    votes       what the neighbours say about every step of a ray
    prices      what everything costs, and the graph that comes out
    graph       edges, prices and the cost, in whole numbers
    exact       the best numbers, and the check of the proof
    blocks      the same for a big graph, block by block
    stages      the heights that are seen best, first: the graph in stages, each with its own proof
    switches    the whole turns by which solutions at other prices differ, and how to take one out or put one in
    circle      is such a turn seen all the way round? what v3 and m7 say
    choice      the settings file that says which of these turns the result has, and what speaks for it
    foreseen    rays that a test version has left out: do the turns agree with their count?
    how_sure    how likely every number is the one of its piece of papyrus, 0 to 100
    folder      one file for every step; what is done isn't done again
    run         all steps, from counted rays to the table of turns, which crossdate.export.lay lays through the numbered crossings
"""
