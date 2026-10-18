# DATA422_Team6

# Sources and Data Overview
We will study geographic patterns in Seattle arrests and possible relationships with demographics using three CSV datasets:

SPD Arrest Data (Seattle Police Department)	143,993 rows × 34 columns	Arrest-related rows; arrest numbers can repeat
2020 Seattle Census Tracts (Seattle geographic data)	177 rows × 14 columns	Census tract
ACS Selected Population Profile — US (U.S. Census Bureau)	345 rows × 295 columns	National demographic measure, with population groups as columns

# Special Properties and Wrangling
In Python/RStudio, we plan to examine missing values, check duplicates, standardize data types and geographic identifiers, and perform exploratory analysis. Seattle Police Departmen's Arrest Number identifies arrests but is not unique per CSV row because one arrest can be linked to multiple offenses. We plan to generate a row-level Arrest_Record_ID while preserving Arrest Number for counting distinct arrests. SPD's Census Block 2020 is text combining tract and block identifiers separated by a period.

# Joining and Analysis
As shown in our flowchart, we intend to derive SPD.Derived_Tract_GEOID from Census Block 2020, validate its format, and match it to Seattle tracts' GEOID20. The uploaded ACS file is national-level and has no tract-level GEOID, so the diagram's proposed ACS.GEOID -> Tracts.GEOID20 join cannot yet be performed. We will seek tract-level ACS demographics or use the existing file only for national context. With a matching tract-level population denominator, we will calculate and compare arrest rates by area.

# Storage, Pipeline, and Output
Our Team 6 GitHub repository will hold project scripts and cleaned outputs; the Documentation/ directory will contain this README, the Excel data dictionary, and the flowchart. The proposed pipeline is CSV sources -> GitHub -> Python/RStudio -> exploratory analysis -> cleaning -> geographic matching -> arrest-rate calculations -> cleaned/merged data -> visualizations and final report. Large source files may need external storage or links if GitHub limits apply.
