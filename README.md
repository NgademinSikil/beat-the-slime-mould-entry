# Beat the slime mould — entry

`entry.py` grows a tube-flow network (Tero et al., *Science* 327:439,
2010, as in the kit's `blob.py`) between food sources: the peaks plus the
most crowded cells. How many food sources, how closely spaced, the flow
exponent, and the coverage target all adapt to how much of the population
lives in dense cells, so a dense city gets a denser network than a
spread-out one.

The grown network is contracted into chains between junctions, then links
are pruned and straight shortcuts added while that improves one trade-off:
track length plus penalties for missing targets on people near track,
detour between peaks, and cut-off share.

One recipe for every city, deterministic, no internet, no stored networks.

Run: `python entry.py city.json network.json` (numpy + scipy only).
