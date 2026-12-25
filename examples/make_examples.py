"""Creates the two fictional tenders and the documents of the companies that bid.

Run: python examples/make_examples.py

"council_it" is the example in the app and the final test. "university_catering"
was used to choose the prompts, so its results are not reported as a test.
All organisations, people and numbers are invented.
"""

from datetime import datetime, timezone
from pathlib import Path

import docx
from fpdf import FPDF
from fpdf.fonts import FontFace

HERE = Path(__file__).parent
FIXED_TIME = datetime(2026, 12, 1, tzinfo=timezone.utc)  # so files do not change on every run


class Paper(FPDF):
    def __init__(self, title, footer, color):
        super().__init__()
        self.paper_title, self.paper_footer, self.color = title, footer, color
        self.set_creation_date(FIXED_TIME)
        self.set_margins(22, 20)
        self.set_auto_page_break(True, 24)

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", size=8)
        self.set_text_color(110)
        self.cell(0, 6, self.paper_title, new_x="LMARGIN", new_y="NEXT")
        self.ln(5)

    def footer(self):
        self.set_y(-16)
        self.set_font("Helvetica", size=8)
        self.set_text_color(110)
        self.cell(0, 6, f"{self.paper_footer}    Page {self.page_no()}")


def write_pdf(path, title, footer, content, color=(24, 62, 88)):
    pdf = Paper(title, footer, color)
    pdf.add_page()
    for kind, *values in content:
        if kind == "title":
            pdf.set_font("Helvetica", "B", 22)
            pdf.set_text_color(*color)
            pdf.multi_cell(0, 10, values[0], align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(3)
        elif kind == "h":
            if pdf.get_y() > 240:
                pdf.add_page()
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(*color)
            pdf.multi_cell(0, 7, values[0], align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
        elif kind == "p":
            pdf.set_font("Helvetica", size=10.5)
            pdf.set_text_color(30)
            pdf.multi_cell(0, 5.6, values[0], align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2.2)
        elif kind == "b":
            pdf.set_font("Helvetica", size=10.5)
            pdf.set_text_color(30)
            for item in values[0]:
                pdf.set_x(28)
                pdf.multi_cell(0, 5.6, f"\x95 {item}", align="L", new_x="LMARGIN", new_y="NEXT")
                pdf.ln(0.8)
            pdf.ln(1.4)
        elif kind == "t":
            pdf.set_font("Helvetica", size=9.5)
            pdf.set_text_color(30)
            pdf.set_draw_color(190)
            style = FontFace(emphasis="BOLD", color=color, fill_color=(236, 240, 243))
            with pdf.table(
                values[0], col_widths=values[1], headings_style=style, line_height=6.5, text_align="LEFT"
            ):
                pass
            pdf.ln(4)
        elif kind == "page":
            pdf.add_page()
    pdf.output(path)


def write_docx(path, content):
    document = docx.Document()
    document.core_properties.created = document.core_properties.modified = FIXED_TIME
    for kind, *values in content:
        if kind == "title":
            document.add_heading(values[0], 0)
        elif kind == "h":
            document.add_heading(values[0], 1)
        elif kind == "p":
            document.add_paragraph(values[0])
        elif kind == "b":
            for item in values[0]:
                document.add_paragraph(item, style="List Bullet")
        elif kind == "t":
            table = document.add_table(rows=0, cols=len(values[0][0]), style="Light Grid Accent 1")
            for row in values[0]:
                for cell, text in zip(table.add_row().cells, row):
                    cell.text = text
    document.save(path)


# --- Example 1: a city council buys IT support --------------------------

COUNCIL_TENDER = [
    ("title", "Invitation to Tender"),
    ("p", "Managed IT Support and Cyber Security Services"),
    ("t", [
        ("Buyer", "Northmere City Council"),
        ("Reference", "NCC-ICT-2027-014"),
        ("Bids must arrive by", "12:00 on 26 February 2027"),
        ("Contract start", "1 June 2027"),
        ("Estimated value", "£2.4 million over four years"),
    ], (35, 65)),
    ("h", "1 About this contract"),
    ("p", "1.1 Northmere City Council serves 310,000 residents from 14 sites and has 2,900 staff. Its current IT support contract ends on 31 May 2027."),
    ("p", "1.2 The Council is looking for one supplier to run its IT service desk, look after its network and protect its systems against cyber attacks."),
    ("p", "1.3 The contract will run for four years. The Council can extend it twice, each time by one year."),
    ("p", "1.4 The Council will give the Supplier read access to its ticket history at least four weeks before the contract starts. The Council shall pay correct invoices within 30 days."),
    ("h", "2 How to bid"),
    ("p", "2.1 Bids must be sent through the Council's tender portal by 12:00 on 26 February 2027. Late bids will not be opened."),
    ("p", "2.2 The technical response must not be longer than 25 pages. The Bidder must include these documents:"),
    ("b", [
        "the Form of Tender in Annex A, signed by a director;",
        "the completed price list in Annex B;",
        "a CV of the proposed Service Delivery Manager.",
    ]),
    ("p", "2.3 Questions must be asked through the portal no later than 5 February 2027. The Council will answer within five working days and will share each answer with all bidders."),
    ("page",),
    ("h", "3 Conditions of participation"),
    ("p", "These conditions are pass or fail. The Council rejects a bid that fails one of them and does not score it."),
    ("h", "3.1 Insurance"),
    ("p", "On the day of the bid the Bidder must have:"),
    ("b", [
        "public liability insurance of at least £5 million for each claim;",
        "professional indemnity insurance of at least £5 million for each claim;",
        "employer's liability insurance of at least £10 million.",
    ]),
    ("h", "3.2 Certificates"),
    ("p", "The Bidder must hold a valid ISO/IEC 27001 certificate that covers managed IT services. The Bidder must hold a valid Cyber Essentials Plus certificate on the bid deadline. The Bidder should hold an ISO 9001 certificate for quality management."),
    ("h", "3.3 Financial standing"),
    ("p", "The Bidder must have had an average turnover of at least £3 million a year over its last three financial years."),
    ("h", "3.4 Experience"),
    ("p", "The Bidder must have delivered at least three IT service desk contracts for public sector customers in the last five years. At least one contract must have covered more than 2,000 users."),
    ("h", "3.5 People"),
    ("p", "The proposed Service Delivery Manager must hold the ITIL 4 Managing Professional certificate. All staff who can access Council systems must have passed a Baseline Personnel Security Standard (BPSS) check."),
    ("h", "3.6 Responsible business"),
    ("p", "The Bidder must have published a Carbon Reduction Plan that commits to net zero by 2050 or earlier. The Bidder must have a modern slavery statement that its board approved in the last 12 months."),
    ("page",),
    ("h", "4 The service"),
    ("h", "4.1 Service desk"),
    ("p", "4.1.1 The service desk must be open from 07:00 to 19:00, Monday to Friday, except on public holidays."),
    ("p", "4.1.2 The Supplier must answer 90% of calls within 30 seconds."),
    ("p", "4.1.3 The Supplier must respond to critical incidents within 15 minutes, 24 hours a day and seven days a week."),
    ("p", "4.1.4 The Supplier must solve at least 95% of critical incidents within four hours."),
    ("p", "4.1.5 The Council uses ServiceNow. The Supplier's ticket system should connect to ServiceNow."),
    ("p", "4.1.6 The Supplier should place an engineer at the Council's main office on two days a week."),
    ("h", "4.2 Security"),
    ("p", "4.2.1 The Supplier must watch the Council's network for security events 24 hours a day, every day of the year, with its own analysts."),
    ("p", "4.2.2 All Council data, including support tickets, must be stored and processed in the United Kingdom."),
    ("p", "4.2.3 The Supplier must encrypt Council data with AES-256 at rest and with TLS 1.2 or higher in transit."),
    ("p", "4.2.4 The Supplier shall use multi-factor authentication for every administrator account."),
    ("p", "4.2.5 An independent company must carry out a penetration test of the Supplier's systems at least once a year."),
    ("p", "4.2.6 The Supplier must report a security breach to the Council within 24 hours after it finds it."),
    ("p", "4.2.7 The Supplier must back up Council data every day and must test a full restore at least every three months."),
    ("p", "4.2.8 The Supplier must have a business continuity plan and must test it at least once a year."),
    ("page",),
    ("h", "5 Working together"),
    ("p", "5.1 The Supplier must send the Council a service report every month. The Council will review the report and can ask for changes."),
    ("p", "5.2 The Supplier shall hold a review meeting with the Council at least every three months."),
    ("p", "5.3 At the end of the contract the Supplier must hand over all Council data in an open file format within 30 days."),
    ("p", "5.4 The Supplier must employ at least two apprentices during the contract."),
    ("p", "5.5 The Supplier should run a cyber security awareness course for Council staff every year."),
    ("h", "6 How bids are scored"),
    ("p", "Quality counts for 60% and price counts for 40%. Two Council officers will score each answer from 0 to 5. The Council does not have to accept the lowest price."),
    ("t", [
        ("Quality question", "Weight"),
        ("Running the service desk", "25%"),
        ("Cyber security", "20%"),
        ("Taking over the service", "10%"),
        ("Social value", "5%"),
    ], (70, 30)),
]

TARNBROOK_PROFILE = [
    ("title", "Tarnbrook Digital Ltd: company profile"),
    ("p", "Tarnbrook Digital is an IT services company in Leeds. We started in 2011 and now have 64 employees, including three apprentices. We run service desks, networks and security services for organisations with 200 to 4,000 users."),
    ("h", "Finances"),
    ("p", "Our financial year ends on 31 March. The figures below come from our audited accounts."),
    ("t", [
        ("Financial year", "Turnover", "Profit before tax"),
        ("2023/24", "£4.1 million", "£310,000"),
        ("2024/25", "£4.6 million", "£355,000"),
        ("2025/26", "£5.2 million", "£402,000"),
    ]),
    ("h", "How we work with customers"),
    ("p", "Every customer has a named Service Delivery Manager. Customers receive a service report in the first week of each month. We meet each customer every quarter to review the service and agree improvements."),
    ("h", "Responsible business"),
    ("p", "Our board approved the current modern slavery statement on 8 September 2026. It is published on our website. We recycle old equipment through a licensed partner and give staff a cycle to work scheme."),
    ("h", "Quality"),
    ("p", "We follow a written quality manual. We plan to apply for ISO 9001 certification in autumn 2027."),
]

TARNBROOK_INSURANCE = [
    ("title", "Insurance schedule"),
    ("p", "Policyholder: Tarnbrook Digital Ltd. Broker: Hexley & Moor Insurance Brokers. This schedule shows the cover in force on the date of issue, 4 November 2026."),
    ("t", [
        ("Type of cover", "Limit", "Valid until"),
        ("Public liability", "£10 million for each claim", "30 September 2027"),
        ("Professional indemnity", "£2 million for each claim", "30 September 2027"),
        ("Employer's liability", "£10 million", "30 September 2027"),
        ("Cyber insurance", "£1 million in total", "30 September 2027"),
    ], (34, 38, 28)),
    ("p", "The policyholder can ask for a higher limit during the year. The insurer decides about each request within ten working days."),
]

TARNBROOK_CERTIFICATES = [
    ("title", "Certificate register"),
    ("p", "The Compliance Manager keeps this register and checks it every quarter. Last check: 2 November 2026."),
    ("t", [
        ("Certificate", "Scope", "Valid until"),
        ("ISO/IEC 27001:2022", "Managed IT services, service desk and hosting", "14 October 2028"),
        ("Cyber Essentials Plus", "Whole company", "31 January 2027"),
        ("ISO 14001:2015", "Leeds office", "22 May 2028"),
    ], (32, 45, 23)),
    ("p", "Copies of the certificates are in the compliance folder. The register does not list certificates of individual employees."),
]

TARNBROOK_CASES = [
    ("title", "Case studies"),
    ("h", "Wexcombe Borough Council"),
    ("p", "Service: IT service desk and network support for 1,250 users. Contract period: April 2022 to today. We moved the service desk from the previous supplier in ten weeks. User satisfaction rose from 71% to 90%."),
    ("h", "Harlow Vale NHS Trust"),
    ("p", "Service: IT service desk for 3,400 users at six hospitals and clinics. Contract period: July 2023 to June 2026. We solved 78% of calls during the first contact."),
    ("h", "Brightline Logistics plc"),
    ("p", "Service: IT service desk and laptop support for 900 users of a private delivery company. Contract period: January 2024 to today. We replaced 850 laptops without closing a depot."),
]

TARNBROOK_HANDBOOK = """# Service desk handbook

Version 6.2, approved by the Head of Service on 12 October 2026.

## Opening hours

The service desk is open from 07:00 to 20:00, Monday to Friday. It is closed on public holidays. Outside these hours an on-call engineer handles critical incidents.

## Phone calls

Our standard is to answer 90% of calls within 60 seconds. In the last 12 months we answered 92% of calls within 60 seconds.

## Incidents

| Priority | Example | We respond within | Available |
| Critical | Nobody can work | 15 minutes | 24 hours a day, seven days a week |
| High | One team cannot work | 1 hour | Opening hours |
| Normal | One person has a problem | 4 hours | Opening hours |

In the last 12 months we solved 91% of critical incidents within four hours.

## Tools

Our ticket system is TicketHarbor. It has ready-made connections to ServiceNow, Jira and Microsoft Teams. Customers can follow their tickets on a web page.
"""

TARNBROOK_SECURITY = [
    ("title", "Information security policy"),
    ("p", "Owner: Chief Information Security Officer. Version 9, approved on 17 August 2026. This policy covers all employees, contractors and systems of Tarnbrook Digital Ltd."),
    ("h", "1 People"),
    ("p", "Every employee and contractor passes a Baseline Personnel Security Standard (BPSS) check before they get access to a customer system. All employees take a security course when they join and once a year after that."),
    ("h", "2 Access"),
    ("p", "Multi-factor authentication is switched on for all administrator accounts and for all remote access. Managers check access rights every six months."),
    ("h", "3 Where data is kept"),
    ("p", "Customer data on our hosting platform is stored in two data centres, in Manchester and Slough. Support tickets are stored in TicketHarbor, which runs in a data centre in Dublin, Ireland."),
    ("h", "4 Encryption"),
    ("p", "Stored customer data is encrypted with AES-256. Data that travels over a network is protected with TLS 1.3."),
    ("h", "5 Monitoring"),
    ("p", "Our security analysts watch customer networks from 08:00 to 18:00, Monday to Friday. Outside these hours, automatic alerts go to the on-call engineer."),
    ("h", "6 Testing"),
    ("p", "An independent testing company carries out a penetration test of our systems every year. The last test was in May 2026 and found no critical problems."),
    ("h", "7 Incidents and breaches"),
    ("p", "We inform customers about a security breach within 72 hours after we find it. The Chief Information Security Officer writes a report for each breach."),
    ("h", "8 Backup and continuity"),
    ("p", "Backups of customer data run every night. We test a full restore once a year. Our business continuity plan was last tested in March 2024."),
]

TARNBROOK_PEOPLE = [
    ("title", "Key people"),
    ("h", "Priya Raman, Service Delivery Manager"),
    ("p", "Priya has managed IT services for 11 years and joined Tarnbrook Digital in 2019. Certificates: ITIL 4 Foundation, PRINCE2 Practitioner. Priya leads the Wexcombe Borough Council contract."),
    ("h", "Tom Achterberg, Chief Information Security Officer"),
    ("p", "Tom is responsible for security and compliance. Certificates: CISSP, CISM. Tom joined in 2016."),
    ("h", "Megan Oyelaran, Head of Service"),
    ("p", "Megan leads the service desk team of 22 people. Certificates: ITIL 4 Managing Professional. Megan joined in 2014."),
]

# --- Example 2: a university buys catering ------------------------------

UNIVERSITY_TENDER = [
    ("title", "Request for Proposals: Campus Catering"),
    ("t", [
        ("Issued by", "Eastmarsh University"),
        ("Tender number", "EMU/2027/031"),
        ("Closing date", "15 March 2027"),
        ("Start of the contract", "1 August 2027"),
        ("Budget", "£900,000 a year"),
    ], (35, 65)),
    ("h", "1 Introduction"),
    ("p", "1.1 Eastmarsh University has 9,000 students on one campus. The University wants one caterer for its two restaurants and four coffee bars."),
    ("p", "1.2 The University will provide the kitchens and will pay for gas, water and electricity. The University must approve all prices before each term."),
    ("h", "2 Sending your proposal"),
    ("p", "2.1 Proposals must reach the Procurement Office by email no later than 15 March 2027."),
    ("p", "2.2 The proposal must contain a sample menu for four weeks and a signed declaration of honour. It should not be longer than 30 pages."),
    ("h", "3 Minimum requirements for caterers"),
    ("p", "The Caterer must have:"),
    ("b", [
        "a food hygiene rating of 5 at every site it runs;",
        "public liability insurance of at least £10 million;",
        "a valid ISO 22000 certificate;",
        "at least five years of experience in catering for schools or universities.",
    ]),
    ("p", "The Caterer must have served at least 1,500 meals a day at one site. The kitchen manager must hold a Level 4 Award in Food Safety. A Fairtrade licence would be desirable."),
    ("h", "4 The service"),
    ("h", "4.1 Food"),
    ("p", "The Caterer must offer at least two vegan main dishes every day. At least 30% of the ingredients must come from farms within 50 miles of the campus. The Caterer shall show the 14 main allergens on every label."),
    ("p", "All eggs must be free-range. The Caterer should offer a halal dish every day."),
    ("h", "4.2 Opening hours and staff"),
    ("p", "The main restaurant must be open from 08:00 to 20:00 on every day of the week during term. All staff who handle food must have a Level 2 food hygiene certificate. The Caterer must pay all staff at least the real Living Wage."),
    ("h", "4.3 Environment"),
    ("p", "The Caterer must not use single-use plastic cutlery or cups. Food waste must be weighed every day and reported every month. The Caterer must collect used cooking oil for recycling."),
    ("h", "4.4 Payment and complaints"),
    ("p", "The tills must accept contactless cards and the student card. The Caterer must answer complaints within two working days. The University will send a list of complaints each week."),
]

COPPERLEAF_OVERVIEW = [
    ("title", "About Copperleaf Kitchens Ltd"),
    ("p", "Copperleaf Kitchens has cooked for schools and colleges since 2015. We run nine sites and employ 118 people. Our largest site, Dunmore College, serves 1,150 meals a day."),
    ("h", "Quality"),
    ("t", [
        ("Site", "Food hygiene rating", "Last inspection"),
        ("Dunmore College", "5", "March 2026"),
        ("Ashby High School", "4", "June 2026"),
        ("Other seven sites", "5", "2025 and 2026"),
    ]),
    ("p", "Our ISO 22000 certificate is valid until 30 November 2028. We hold a Fairtrade licence for coffee, tea and sugar."),
    ("h", "Staff"),
    ("p", "All kitchen and serving staff pass the Level 2 food hygiene certificate before their first shift. We are an accredited real Living Wage employer. Our kitchen managers hold the Level 3 Award in Food Safety."),
]

COPPERLEAF_INSURANCE = [
    ("title", "Certificate of insurance"),
    ("p", "Insured: Copperleaf Kitchens Ltd. Public liability: £10 million. This cover is valid until 28 February 2027. Employer's liability: £10 million. This cover is valid until 31 December 2027."),
]

COPPERLEAF_OPERATIONS = """# How we run a kitchen

## Menus

Every daily menu has three vegan main dishes and one dish with fish. All eggs are free-range and come from two farms in the county. In 2026, 22% of our ingredients came from farms within 50 miles of our sites.

Every label shows the ingredients and the 14 main allergens.

## Opening hours

Our restaurants are open from 08:00 to 18:00, Monday to Friday. We can open for events in the weekend.

## Environment

We stopped using single-use plastic cutlery in 2024. Our cold drinks are still served in single-use plastic cups. A licensed company collects used cooking oil every two weeks and turns it into biofuel. We weigh food waste once a week.

## Tills and complaints

All tills accept contactless cards. We answer every complaint within one working day.
"""


def main():
    council = HERE / "council_it"
    company = council / "company"
    company.mkdir(parents=True, exist_ok=True)
    write_pdf(council / "tender.pdf", "Managed IT Support and Cyber Security Services", "Northmere City Council, NCC-ICT-2027-014", COUNCIL_TENDER)
    write_docx(company / "company_profile.docx", TARNBROOK_PROFILE)
    write_pdf(company / "insurance_schedule.pdf", "Insurance schedule", "Hexley & Moor Insurance Brokers", TARNBROOK_INSURANCE, (90, 50, 60))
    write_pdf(company / "certificate_register.pdf", "Certificate register", "Tarnbrook Digital Ltd", TARNBROOK_CERTIFICATES, (30, 80, 70))
    write_docx(company / "case_studies.docx", TARNBROOK_CASES)
    (company / "service_desk_handbook.md").write_text(TARNBROOK_HANDBOOK, encoding="utf-8")
    write_pdf(company / "security_policy.pdf", "Information security policy", "Tarnbrook Digital Ltd, version 9", TARNBROOK_SECURITY, (30, 80, 70))
    write_docx(company / "key_people.docx", TARNBROOK_PEOPLE)

    university = HERE / "university_catering"
    company = university / "company"
    company.mkdir(parents=True, exist_ok=True)
    write_pdf(university / "tender.pdf", "Request for Proposals: Campus Catering", "Eastmarsh University, EMU/2027/031", UNIVERSITY_TENDER, (110, 40, 30))
    write_docx(company / "about_us.docx", COPPERLEAF_OVERVIEW)
    write_pdf(company / "insurance_certificate.pdf", "Certificate of insurance", "Copperleaf Kitchens Ltd", COPPERLEAF_INSURANCE)
    (company / "kitchen_operations.md").write_text(COPPERLEAF_OPERATIONS, encoding="utf-8")


if __name__ == "__main__":
    main()
