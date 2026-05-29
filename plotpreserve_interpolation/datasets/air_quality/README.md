# Air Quality Monthly Clean Dataset

Source: `air+quality\AirQualityUCI.csv`

Cleaning:
- Parsed `Date` and `Time` into ISO `date`, `time`, `month`, and `hour` fields.
- Removed dashboard data points where `T` or `AH` was missing or encoded as `-200`.
- Exported only the dashboard fields: `id`, `date`, `time`, `month`, `hour`, `level`, `T`, and `AH`.

Level definitions:
- `night`: 00:00-05:59
- `morning`: 06:00-11:59
- `afternoon`: 12:00-17:59
- `evening`: 18:00-23:59

Export:
- Raw rows read: 9,357
- Clean rows exported: 8,991
- Month files exported: 14
- Monthly row counts are in `summary.csv`.
