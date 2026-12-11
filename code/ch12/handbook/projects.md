# Project Guide

## Project I overview
Project I is an individual project on image classification. Students fine-tune a pretrained convolutional network on a dataset of waste photos, compare at least two training strategies, and explain one prediction with Grad-CAM. Project I is due on 14 November at 23:59.

## Project I deliverables
Submit a ZIP file containing a Jupyter notebook that runs from top to bottom without errors, a report of at most four pages in PDF, and a README that says how to reproduce the results. Large model checkpoints must not be included; give a download link instead. The ZIP file must be smaller than 50 MB.

## Project I marking scheme
Project I is marked out of 100: 30 points for correctness of the code and the experiments, 25 points for the analysis of results, 20 points for the Grad-CAM explanation, 15 points for the clarity of the report and 10 points for reproducibility. A notebook that does not run loses the reproducibility points.

## Project presentations
In weeks 14 and 15 every student presents Project I to the class in five minutes, followed by two minutes of questions. The presentation is marked as part of the clarity points of Project I. Slides must be uploaded to the course website by 09:00 on the day of the presentation.

## Project I data
The waste photos for Project I are provided on the course website as a ZIP archive with a fixed split into training, validation and test folders. Students must not move photos between the folders, and the test folder may only be used once, for the final numbers in the report. Students may add their own photos to the training folder if they describe them in the report.

## Submission system
All work is submitted through the course website. The website records the submission time, and the last submission before the deadline is the one that is marked. If the website is down near the deadline, email the file to the instructor immediately; the email time is then used as the submission time.

## Compute for projects
Each student has a GPU quota of 20 hours per month on the faculty cluster. Quota does not carry over between months. Students who run out of quota should train smaller models, use fewer epochs, or use the free notebook services described in the lab guide.
