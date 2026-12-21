# Mangrove belowground biomass

Extract the 1991–2020 map from [Beck V3](https://doi.org/10.6084/m9.figshare.21789074.v2)
under the configured base data directory at
`coastal_carbon/Beck_Koppen_Geiger_V3/1991_2020/koppen_geiger_0p00833333.tif`.
A missing configured file stops the run. For legacy runs, set
`p.mangrove_koppen_path = None` and optionally supply `p.precipitation_path`.

Multiply dry aboveground biomass by the root-to-shoot ratio, then multiply
by 0.39 to estimate belowground carbon. The ratios come from the IPCC
Wetlands Supplement, Table 4.5. The numerical assignments are project
assumptions informed by comparing the 2000 AGB and BGB grids in
[Wang et al.](https://doi.org/10.6084/m9.figshare.27759558) with their climate grid.
Their published table gives regional ratios without a complete code lookup.

| Beck codes | Ratio |
| --- | --- |
| 1, 2, 3 | 0.49 |
| 4, 5, 6, 7, 9 | 0.29 |
| 11, 12, 14, 15 | 0.96 |
| 8, 26 | 0.96 (project proxies) |

Sample the climate cell containing each mangrove cell centre. For missing
climate values, search for the nearest nonzero climate cell centre within
approximately 5 km using a local longitude correction. This project limit
bounds extrapolation across water. For remaining gaps or unassigned codes,
use 0.49 below 23.5 degrees absolute latitude and 0.96 elsewhere.
The run logs hectares assigned directly, by proximity, and by fallback.
