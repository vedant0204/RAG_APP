"""Creates three more fictional cases: a security review, a grant and a supplier audit.

Run: python examples/more_examples.py

They show the other jobs the app can do. Like the first two, everything in them
is invented, and their answer keys in eval/ were written before a model ran.
"""

from make_examples import HERE, write_docx, write_pdf

# --- A bank checks the security of a software supplier --------------------

BANK = [
    ("title", "Supplier Security Requirements"),
    ("p", "Payroll software for 6,000 employees"),
    ("t", [
        ("Issued by", "Harrow Vale Bank"),
        ("Reference", "HVB-TPR-0488"),
        ("Answers due by", "19 March 2027"),
        ("Planned start", "3 May 2027"),
        ("Contract value", "£410,000 a year"),
    ], (35, 65)),
    ("h", "1 Purpose"),
    ("p", "1.1 Harrow Vale Bank checks every supplier that stores data about its customers or employees. The Bank will review the answers within 15 working days."),
    ("p", "1.2 The Bank may visit the Supplier's offices once a year."),
    ("h", "2 What to send"),
    ("p", "2.1 The Supplier must send its answers by 19 March 2027. The Supplier must attach the summary of its latest penetration test and a list of all subcontractors that can see Bank data."),
    ("h", "3 Conditions before contract"),
    ("p", "The Bank does not sign a contract if one of these conditions is not met."),
    ("p", "3.1 The Supplier must hold a valid ISO/IEC 27001 certificate or a SOC 2 Type II report that is not older than 12 months."),
    ("p", "3.2 The Supplier must have cyber insurance of at least £5 million."),
    ("p", "3.3 The Supplier must have a named Data Protection Officer."),
    ("p", "3.4 The Supplier must not have had a reportable data breach in the last 24 months."),
    ("page",),
    ("h", "4 Security during the contract"),
    ("h", "4.1 Access"),
    ("p", "4.1.1 Multi-factor authentication must be used for all employees, not only for administrators."),
    ("p", "4.1.2 Access rights must be reviewed at least every three months."),
    ("p", "4.1.3 The Supplier must remove the access of a leaver within 24 hours."),
    ("h", "4.2 Data"),
    ("p", "4.2.1 Bank data must be stored in the United Kingdom or the European Union."),
    ("p", "4.2.2 The Supplier must encrypt Bank data at rest with AES-256 or stronger."),
    ("p", "4.2.3 The Supplier must delete all Bank data within 30 days after the contract ends and must send a deletion certificate."),
    ("p", "4.2.4 The Supplier must not use Bank data to train artificial intelligence models."),
    ("h", "4.3 Resilience and incidents"),
    ("p", "4.3.1 The Supplier must be able to restore the service within four hours after a failure."),
    ("p", "4.3.2 The Supplier must inform the Bank about a security incident within 24 hours."),
    ("p", "4.3.3 The Supplier must fix critical vulnerabilities within seven days."),
    ("p", "4.3.4 The Supplier should run a phishing exercise with its staff at least twice a year."),
]

LOOMWORK_OVERVIEW = [
    ("title", "Security overview"),
    ("p", "Loomwork Software Ltd makes payroll software. This overview was approved by the management team on 11 January 2027."),
    ("h", "Certificates and insurance"),
    ("t", [
        ("Item", "Detail", "Valid until"),
        ("ISO/IEC 27001:2022", "Development and hosting of payroll software", "9 April 2028"),
        ("Cyber insurance", "£3 million for each claim", "31 October 2027"),
        ("Professional indemnity", "£5 million for each claim", "31 October 2027"),
    ], (32, 45, 23)),
    ("h", "People"),
    ("p", "Dana Whitlock is our Data Protection Officer. Every employee signs a confidentiality agreement and takes security training each year. We run a phishing exercise with all staff every quarter."),
    ("h", "Hosting"),
    ("p", "The service runs in two data centres in Frankfurt, Germany, and Dublin, Ireland. All stored customer data is encrypted with AES-256."),
    ("h", "Incidents"),
    ("p", "We have not had a reportable data breach since the company started in 2016. If an incident affects a customer, we inform that customer within 48 hours."),
]

LOOMWORK_ACCESS = [
    ("title", "Access control policy"),
    ("p", "Version 4, valid from 1 September 2026."),
    ("h", "Signing in"),
    ("p", "All employees and contractors sign in with multi-factor authentication. Shared accounts are not allowed."),
    ("h", "Reviews"),
    ("p", "Managers review the access rights of their team every six months. The security team keeps a record of each review."),
    ("h", "Joining and leaving"),
    ("p", "The access of an employee who leaves is removed on the last working day, no later than 18:00."),
]

LOOMWORK_OPERATIONS = """# Operations handbook

## Updates and vulnerabilities

We scan all servers every day. We fix critical vulnerabilities within five days and all others within 30 days.

## Backup and recovery

A copy of the database is made every hour. In the last recovery test, on 6 November 2026, the full service was running again after six hours.

## End of a contract

We delete all customer data within 30 days after a contract ends.
"""

# --- A village hall applies for an energy grant ---------------------------

GRANT = [
    ("title", "Community Energy Fund: call for applications"),
    ("t", [
        ("Funder", "Calder Reach Foundation"),
        ("Call number", "CEF-2027-02"),
        ("Closing date", "30 April 2027"),
        ("Projects start on", "1 September 2027"),
        ("Grants", "£20,000 to £80,000"),
    ], (35, 65)),
    ("h", "1 About the fund"),
    ("p", "1.1 The Foundation helps local groups to use less energy in buildings that are open to the public. The Foundation will tell applicants about its decision in June 2027."),
    ("h", "2 Who can apply"),
    ("p", "The Foundation rejects applications that do not meet these conditions."),
    ("b", [
        "The applicant must be a registered charity or a community interest company.",
        "The applicant must have been registered for at least three years.",
        "The applicant's yearly income must be below £500,000.",
        "The applicant must own the building or have a lease that runs for at least ten more years.",
        "The board must have at least five trustees who are not related to each other.",
    ]),
    ("h", "3 The project"),
    ("p", "3.1 The project must cut the building's energy use by at least 30%. An independent energy assessor must have confirmed the expected saving."),
    ("p", "3.2 The applicant must pay at least 20% of the project cost from other sources."),
    ("p", "3.3 The project must be finished within 12 months after it starts."),
    ("p", "3.4 The building must be open to the public on at least 200 days a year."),
    ("p", "3.5 The applicant should involve local volunteers in the project."),
    ("h", "4 Money and reports"),
    ("p", "4.1 The applicant must get at least three quotes for every purchase above £5,000."),
    ("p", "4.2 The applicant must send a progress report every three months. The Foundation pays the last 10% after it has received the final report."),
    ("p", "4.3 The applicant must keep all invoices for at least six years."),
    ("h", "5 How to apply"),
    ("p", "5.1 Applications must be sent by email before 30 April 2027. The application must include the latest yearly accounts and a letter of support from the local council."),
]

FERNSIDE_REPORT = [
    ("title", "Trustees' report 2025/26"),
    ("p", "Fernside Village Hall Trust is a registered charity. It was registered on 14 May 2009. The Trust owns the village hall and the land around it."),
    ("h", "Trustees"),
    ("p", "The board has six trustees: Amara Bell, Colin Drury, Hester Novak, Joan Drury, Samir Patel and Wyn Prosser. Colin and Joan Drury are married."),
    ("h", "Use of the hall"),
    ("p", "The hall was open to the public on 264 days in the year. Regular users are a nursery, a lunch club and two choirs."),
    ("h", "Money"),
    ("t", [
        ("Year", "Income", "Spending"),
        ("2024/25", "£88,400", "£81,200"),
        ("2025/26", "£93,700", "£90,100"),
    ]),
    ("p", "The Trust keeps invoices and bank papers for seven years."),
]

FERNSIDE_PLAN = """# Project plan: a warm hall

## What we will do

We will insulate the roof, replace 14 windows and install a heat pump. Work starts on 6 September 2027 and ends on 30 June 2028.

## Costs

| Item | Cost |
| Roof insulation | £18,500 |
| Windows | £21,000 |
| Heat pump | £24,500 |
| Total | £64,000 |

We ask the fund for £54,400. The Trust pays £9,600 from its savings.

## Buying

We have three quotes for the roof, three quotes for the windows and two quotes for the heat pump.

## Volunteers

Twelve volunteers from the village will paint the hall and clear the roof space.
"""

FERNSIDE_ENERGY = [
    ("title", "Energy report: Fernside Village Hall"),
    ("p", "Written by Orla Keane, accredited energy assessor at Brightwell Surveys, on 3 February 2027. Brightwell Surveys does not sell or install equipment."),
    ("h", "Result"),
    ("p", "The hall used 61,000 kWh in 2026. With roof insulation, new windows and a heat pump it will use about 35,400 kWh. That is a saving of 42%."),
]

# --- A fashion retailer audits a factory ----------------------------------

CODE = [
    ("title", "Supplier Code of Conduct 2027"),
    ("t", [
        ("Issued by", "Marlowe & Finch plc"),
        ("Document", "MF-SCC-27"),
        ("Self-assessment due by", "16 April 2027"),
        ("Valid from", "1 July 2027"),
    ], (35, 65)),
    ("h", "1 Purpose"),
    ("p", "1.1 Marlowe & Finch sells clothes in 210 shops. This code explains what we expect from every factory that makes our products. We will visit new suppliers in their first year."),
    ("h", "2 Conditions for every supplier"),
    ("p", "We do not place orders with a factory that fails one of these conditions."),
    ("p", "2.1 The Supplier must not employ anyone younger than 16."),
    ("p", "2.2 Workers must be free to leave, and the Supplier must not keep their passports or identity papers."),
    ("p", "2.3 The Supplier must have passed an independent social audit in the last 12 months."),
    ("p", "2.4 The factory must have a valid fire safety certificate."),
    ("h", "3 Working conditions"),
    ("p", "3.1 Normal working time must not be longer than 48 hours a week, and overtime must not be longer than 12 hours a week."),
    ("p", "3.2 Workers must get at least one free day in every seven days."),
    ("p", "3.3 The Supplier must pay wages at least once a month and must give each worker a written payslip."),
    ("p", "3.4 The Supplier must have a way for workers to complain without giving their name."),
    ("p", "3.5 The Supplier must hold a fire drill at least twice a year."),
    ("h", "4 Environment"),
    ("p", "4.1 Waste water from dyeing must be tested at least every three months."),
    ("p", "4.2 At least half of the electricity must come from renewable sources by the end of 2027."),
    ("p", "4.3 The Supplier must report its greenhouse gas emissions every year."),
    ("p", "4.4 The Supplier should recycle cotton waste."),
    ("h", "5 Proof"),
    ("p", "5.1 The Supplier must send the completed self-assessment by 16 April 2027. The Supplier must attach the latest social audit report."),
    ("p", "5.2 Subcontractors may only be used after Marlowe & Finch has approved them in writing."),
]

ESTRELA_HANDBOOK = [
    ("title", "Employee handbook"),
    ("p", "Estrela Textil Lda, Guimarães. Valid from January 2027. The factory has 184 employees."),
    ("h", "Joining us"),
    ("p", "We only employ people who are 18 or older. Employees show an identity card on the first day. We make a copy and give the card back at once. Every employee can end the contract with 30 days' notice."),
    ("h", "Working time"),
    ("p", "The normal working week has 40 hours, from Monday to Friday. Overtime is voluntary and limited to 10 hours a week. Nobody works on Sundays."),
    ("h", "Pay"),
    ("p", "Wages are paid on the last working day of each month. Everyone receives a written payslip."),
    ("h", "Problems at work"),
    ("p", "If you have a problem, speak to your team leader or to the HR office."),
]

ESTRELA_ENVIRONMENT = [
    ("title", "Environment report 2026"),
    ("p", "Estrela Textil Lda. This report is published every year in February."),
    ("h", "Energy and climate"),
    ("p", "In 2026 we used 2.1 million kWh of electricity. 38% came from the solar panels on our roof and from a green electricity contract. Our greenhouse gas emissions were 1,420 tonnes of CO2, 6% less than in 2025. We plan to buy more green electricity in 2028."),
    ("h", "Water"),
    ("p", "An outside laboratory tests the waste water from the dye house every month. All results in 2026 were within the legal limits."),
    ("h", "Waste"),
    ("p", "A local company turns our cotton waste into filling for mattresses."),
]

ESTRELA_SAFETY = """# Safety and audit log

| Date | Event | Result |
| 12 February 2026 | Social audit by Verity Audits | Passed, two small remarks |
| 20 May 2026 | Fire drill | Building empty after 3 minutes |
| 18 November 2026 | Fire drill | Building empty after 2 minutes 40 seconds |

The fire safety certificate of the factory is valid until 30 November 2028.

The next social audit is planned for May 2027.
"""


def main():
    bank = HERE / "bank_security"
    grant = HERE / "energy_grant"
    code = HERE / "supplier_code"
    for folder in (bank, grant, code):
        (folder / "company").mkdir(parents=True, exist_ok=True)

    write_pdf(bank / "tender.pdf", "Supplier Security Requirements", "Harrow Vale Bank, HVB-TPR-0488", BANK, (60, 40, 90))
    write_pdf(bank / "company" / "security_overview.pdf", "Security overview", "Loomwork Software Ltd", LOOMWORK_OVERVIEW, (20, 70, 110))
    write_docx(bank / "company" / "access_control_policy.docx", LOOMWORK_ACCESS)
    (bank / "company" / "operations_handbook.md").write_text(LOOMWORK_OPERATIONS, encoding="utf-8")

    write_pdf(grant / "tender.pdf", "Community Energy Fund", "Calder Reach Foundation, CEF-2027-02", GRANT, (20, 90, 60))
    write_docx(grant / "company" / "trustees_report.docx", FERNSIDE_REPORT)
    (grant / "company" / "project_plan.md").write_text(FERNSIDE_PLAN, encoding="utf-8")
    write_pdf(grant / "company" / "energy_report.pdf", "Energy report", "Brightwell Surveys", FERNSIDE_ENERGY, (120, 70, 20))

    write_pdf(code / "tender.pdf", "Supplier Code of Conduct 2027", "Marlowe & Finch plc, MF-SCC-27", CODE, (130, 30, 60))
    write_docx(code / "company" / "employee_handbook.docx", ESTRELA_HANDBOOK)
    write_pdf(code / "company" / "environment_report.pdf", "Environment report 2026", "Estrela Textil Lda", ESTRELA_ENVIRONMENT, (20, 90, 100))
    (code / "company" / "safety_and_audit_log.md").write_text(ESTRELA_SAFETY, encoding="utf-8")


if __name__ == "__main__":
    main()
