"""Build the PDF and Word test documents. All content is fictional.

Run with: python eval/make_documents.py
"""

from pathlib import Path

import docx
from fpdf import FPDF

FOLDER = Path(__file__).parent / "documents"

# One string per PDF page.
MANUAL_PAGES = [
    """Aerolite 300 Air Purifier - User Manual

The Aerolite 300 cleans the air in rooms of up to 45 square metres. This manual explains how to set it up, use it and look after it.

In the box: one purifier, one main filter (part AF-310), one washable pre-filter, one power cable and this manual.

Place the purifier on a flat floor, at least 30 cm from walls and furniture. Do not use it in a bathroom or outdoors.""",
    """First use

Remove the plastic wrapping from the main filter before switching the purifier on. Open the back cover by pressing the two clips, take the filter out, remove the wrapping and put the filter back with the arrow pointing inwards.

Connect the power cable and press the power button once. The purifier measures the air for 60 seconds before the first reading appears. A faint smell during the first few hours is normal.""",
    """Controls and modes

Auto mode changes the fan speed according to the air quality. Sleep mode runs the fan at its lowest speed, turns off the display and makes 22 decibels of noise. Turbo mode runs at full speed for 20 minutes, makes 54 decibels of noise and then returns to Auto.

To set the timer, hold the clock button for 3 seconds and then press it to choose 2, 4 or 8 hours. To lock the buttons so that children cannot change the settings, hold the lock button for 5 seconds.""",
    """Air quality light

A blue light means the air is good. A yellow light means it is moderate. A red light means it is poor.

The particle sensor is behind the small door on the right-hand side. Clean it every two months with a dry cotton bud. Never use water or alcohol on the sensor.""",
    """Filters and cleaning

Vacuum the washable pre-filter every two weeks. It can be rinsed with cold water, and must be fully dry before it goes back in.

The main filter cannot be washed. Replace it every 9 months, or when the filter light turns on. Use only part AF-310. After replacing it, hold the reset button for 7 seconds until the filter light goes out.""",
    """Problems

If the display shows C1, the fan is blocked: unplug the purifier and remove anything caught in the grille. If the display shows C4, the back cover is open. If the display shows C6, the sensor has failed and the purifier needs repair.

If the purifier does not start, check that the back cover is closed on both clips.""",
    """Specifications and guarantee

Power use: 48 watts at full speed and 1 watt on standby. Weight: 6.2 kg. Height: 58 cm.

The purifier is guaranteed for 3 years from the date of purchase. The guarantee does not cover filters or damage caused by using other brands of filter. For repairs, keep the receipt and write to the service centre in Leiden.""",
]

LARGE_MANUAL_PAGES = [
    """Aerolite 500 Air Purifier - User Manual

The Aerolite 500 cleans the air in rooms of up to 80 square metres. It has two fans and two main filters, and it can be controlled with the Aerolite app.

In the box: one purifier, two main filters (part AF-520), one remote control, one power cable and this manual.

Place the purifier on a flat floor, at least 50 cm from walls and furniture.""",
    """First use

Fit both filters before switching the purifier on. Slide each filter into its rail until it clicks. The filters are not wrapped.

Put the battery in the remote control. Connect the power cable and hold the power button for 2 seconds. The purifier measures the air for 90 seconds before the first reading appears.""",
    """Controls and modes

Auto mode changes the fan speed according to the air quality. Night mode makes 27 decibels of noise and dims the display. Boost mode runs both fans at full speed for 45 minutes and makes 61 decibels of noise.

To lock the buttons, press the lock button on the remote control twice. The timer can be set from 1 to 12 hours in the app.""",
    """Connecting to the app

Hold the Wi-Fi button for 4 seconds until the light flashes. Open the Aerolite app, choose Add device and enter the eight-digit code printed under the purifier. Only 2.4 GHz networks are supported.""",
    """Filters and cleaning

The Aerolite 500 has no pre-filter. Vacuum the outside of the main filters once a month. Replace both main filters every 12 months. Use only part AF-520. After replacing them, choose Reset filters in the app.

The particle sensor cleans itself and must not be opened.""",
    """Problems

If the display shows C1, the left fan is blocked. If the display shows C2, the right fan is blocked. If the display shows C4, a filter is missing. If the display shows C9, the connection to the network was lost.""",
    """Specifications and guarantee

Power use: 95 watts at full speed and 2 watts on standby. Weight: 11.4 kg. Height: 74 cm.

The purifier is guaranteed for 5 years from the date of purchase. The remote control is guaranteed for 1 year.""",
]

MINUTES = [
    "Harbour Street Community Garden - Minutes of the spring meeting",
    "The meeting took place on 14 March in the parish hall. Eighteen members attended. Ingrid Solberg led the meeting and Tomas Reyes took the minutes.",
    "Water: The old pump failed twice last summer. Members voted 15 to 3 to replace it with a solar pump, at a cost of 1,240 euros. Farida Haddad will order it before the end of April. Until it arrives, watering is limited to the evenings, after 19:00.",
    "Plots: There are 32 plots and all of them are taken. The waiting list has 11 names. A plot that is left unused for 8 weeks may be given to the next person on the list, after one written warning.",
    "Fees: The yearly fee rises from 35 to 42 euros on 1 June. Members under 25 or over 67 pay half.",
    "Compost: Cooked food and meat must not go into the compost bins, because they attract rats. The bins are turned on the first Saturday of each month. New volunteers should speak to Bram de Wit.",
    "Tools: The shed code will change on 1 April. Members will receive the new code by letter, not by email. The rotavator may only be used by people who have completed the short course with Tomas Reyes.",
    "Open day: The open day will be on 21 June, from 11:00 to 16:00. Priya Nair will organise the plant sale. Money raised will pay for a greenhouse.",
    "Bees: A request to keep two hives next to the north fence was postponed to the autumn meeting, because two members have allergies.",
    "Next meeting: 19 September at 18:30 in the parish hall.",
]
AUTUMN_MINUTES = [
    "Harbour Street Community Garden - Minutes of the autumn meeting",
    "The meeting took place on 19 September in the parish hall. Twenty-three members attended. Ingrid Solberg led the meeting and Lucia Ferrante took the minutes.",
    "Water: The solar pump has worked without problems since May. A second rainwater tank will be bought for 380 euros. Taps will be closed for the winter on 15 November.",
    "Bees: Members voted 14 to 9 to allow one hive, not two, behind the tool shed. Marek Zielinski is responsible for it. A warning sign will be put on the gate.",
    "Open day: About 260 people came to the open day and 910 euros was raised. Members thanked everyone who baked cakes.",
    "Greenhouse: The greenhouse will cost 2,300 euros. The money from the open day will be used, and the rest comes from savings. Building starts in February.",
    "Plots: Three plots became free and were given to people on the waiting list, which now has 9 names. Paths between plots must be at least 60 cm wide.",
    "Compost: One bin was full of plastic plant pots. From now on the bins are turned on the second Saturday of each month.",
    "Theft: Two wheelbarrows were stolen in August. The gate must be locked after 20:00. A new lock will cost 65 euros.",
    "Next meeting: 12 March at 18:30 in the library, because the parish hall is being painted.",
]
PLOT_TABLE = [
    ("Plot size", "Number of plots", "Yearly water allowance"),
    ("Small", "14", "3,000 litres"),
    ("Medium", "12", "5,500 litres"),
    ("Large", "6", "9,000 litres"),
]


def make_pdf(name, pages):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 7, text)
    pdf.output(str(FOLDER / name))


def make_docx(name, paragraphs, table_rows=()):
    document = docx.Document()
    document.add_heading(paragraphs[0])
    for paragraph in paragraphs[1:]:
        document.add_paragraph(paragraph)
    if table_rows:
        table = document.add_table(rows=0, cols=len(table_rows[0]))
        for row in table_rows:
            for cell, text in zip(table.add_row().cells, row):
                cell.text = text
    document.save(str(FOLDER / name))


if __name__ == "__main__":
    make_pdf("aerolite_300_manual.pdf", MANUAL_PAGES)
    make_pdf("aerolite_500_manual.pdf", LARGE_MANUAL_PAGES)
    make_docx("garden_spring_minutes.docx", MINUTES, PLOT_TABLE)
    make_docx("garden_autumn_minutes.docx", AUTUMN_MINUTES)
