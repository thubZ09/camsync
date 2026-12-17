Development runs on short clips, not results.

- `test65s_*`: the first 65 s indoor clip. 4 drops, so drift isn't identifiable (the code withholds the CI below 5 drops); the 81 ppm is not a measurement.
- `light_example_*`: two short daylight clips with about 20 s of overlap. 2 drops. The drift (+204 or −179 ppm depending on the time model) is not identifiable either. These clips exposed the upside-down-phone bug.

The headline numbers are in `../daylight` and `../indoor`.
