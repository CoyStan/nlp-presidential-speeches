# Data card: U.S. presidential speeches

`presidential-speeches.json` holds 1,040 records (1,034 after removing duplicates) of U.S. presidential speeches, from George Washington's first inaugural address (April 30, 1789) to Joe Biden's remarks of February 22, 2023.

## Source and license

- **Publisher:** Miller Center of Public Affairs, University of Virginia.
- **Where:** [data.millercenter.org](https://data.millercenter.org/) (bulk download) and [millercenter.org/the-presidency/presidential-speeches](https://millercenter.org/the-presidency/presidential-speeches).
- **Terms:** The Miller Center's data page says the data are "offered as-is, with no warantee [sic] or support, for the use of the research and academic communities", that "the speeches are in the public domain", and asks users to cite it. It links to no separate license or terms-of-use page (checked December 2, 2026; millercenter.org/terms-of-use returns "not found").
- **How this repository uses it:** the transcripts are redistributed for teaching, on the basis of that public-domain statement, with the requested citation. Questions about the data can go to the contact listed on the Miller Center's data page.
- **Requested citation:** Miller Center of Public Affairs, University of Virginia. "Presidential Speeches: Downloadable Data." data.millercenter.org.

The repository's licenses (MIT for code, CC BY 4.0 for course content) do not apply to the speeches. The titles and URL slugs were written by the Miller Center.

This copy was collected in 2023. The Miller Center's archive keeps growing, so a fresh download will contain more speeches.

## Format

A JSON list. Each record has five string fields:

| Field | Example | Notes |
|---|---|---|
| `title` | `"April 30, 1789: First Inaugural Address"` | Date, colon, title |
| `date` | `"1789-04-30"` | ISO date |
| `president` | `"George Washington"` | 45 distinct names |
| `url` | `"/the-presidency/presidential-speeches/april-30-1789-first-inaugural-address"` | Relative to `https://millercenter.org` |
| `transcript` | `"Fellow Citizens of the Senate and ..."` | Full text, 24.7 MB in total |

`speechlm.load_speeches()` loads it as a pandas DataFrame, converts dates, makes URLs absolute, decodes HTML character codes, and removes duplicates.

## Size and Git

The file is 24.7 MB. GitHub warns about files over 50 MB and rejects files over 100 MB, so it is stored in regular Git. Git LFS is not needed. If a future version grows past 50 MB, compress it (it shrinks to about 8 MB with gzip) or move it to Git LFS or a release asset.

## Known issues (useful for teaching)

- **Duplicates.** 6 speeches appear twice, one pair identical and the rest with small text differences (Benjamin Harrison's four annual messages, Grover Cleveland's 1895 neutrality declaration, George W. Bush's second inaugural). The loader keeps the longest copy.
- **Not only presidential speeches.** A few were given before or after the speaker's presidency, for example Ronald Reagan's "A Time for Choosing" (1964) and "The Republic Must Awaken" (1917), which Warren G. Harding gave while he was a senator.
- **Uneven coverage.** Lyndon B. Johnson has 71 speeches and about 250,000 words; William Henry Harrison and James A. Garfield have one speech each. Nineteenth-century annual messages are very long, so the 1800s supply 37% of all words.
- **Leftover HTML codes.** 223 transcripts contain web-page character codes such as `&#39;` (apostrophe, 802 times) and `&mdash;` (dash, 510 times). The loader converts them with Python's `html.unescape`.
- **Transcripts, not recordings.** Modern transcripts include audience notes such as "(Applause.)", which appears over 2,000 times; older ones reflect printed texts that may differ from what was spoken.
- **No speaker diversity.** Every speaker is a U.S. president, so every speaker is a man. Notebook 7 measures what that does to the language.
