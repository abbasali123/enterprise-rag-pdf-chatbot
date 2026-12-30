"""Generate fictional sample PDFs (Acme Corp) used for the demo and the eval dataset."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"

DOCS = {
    "acme_employee_handbook.pdf": (
        "Acme Corp Employee Handbook (fictional sample)",
        [
            (
                "Annual Leave",
                [
                    "Full-time employees receive 24 days of paid vacation per calendar year. "
                    "Vacation accrues monthly and up to 5 unused days may be carried over into the next year.",
                    "Requests for more than 5 consecutive days must be submitted to the line manager at least 3 weeks in advance.",
                ],
            ),
            (
                "Sick Leave",
                [
                    "Employees are entitled to 10 days of paid sick leave per year. "
                    "A medical certificate is required for absences longer than 3 consecutive days.",
                ],
            ),
            (
                "Remote Work",
                [
                    "Employees may work remotely up to 3 days per week with manager approval. "
                    "Core collaboration hours are 10:00 to 15:00 in the employee's local time zone.",
                    "Employees working remotely must use the company VPN and a company-managed laptop.",
                ],
            ),
            (
                "Parental Leave",
                [
                    "Primary caregivers receive 16 weeks of fully paid parental leave. "
                    "Secondary caregivers receive 6 weeks of fully paid parental leave.",
                ],
            ),
        ],
    ),
    "acme_security_policy.pdf": (
        "Acme Corp Information Security Policy (fictional sample)",
        [
            (
                "Passwords and Authentication",
                [
                    "Passwords must be at least 14 characters long and must not be reused across systems. "
                    "Multi-factor authentication is mandatory for all employee accounts.",
                    "Passwords must be rotated every 180 days or immediately after a suspected compromise.",
                ],
            ),
            (
                "Incident Reporting",
                [
                    "Any suspected security incident must be reported to the Security Operations Center within 1 hour "
                    "of discovery using the security hotline or the incident portal.",
                    "Employees must not attempt to investigate or delete evidence of an incident themselves.",
                ],
            ),
            (
                "Data Classification",
                [
                    "Company data is classified as Public, Internal, Confidential or Restricted. "
                    "Restricted data, such as customer payment details, must be encrypted at rest and in transit.",
                ],
            ),
            (
                "Remote Access",
                [
                    "Remote access to internal systems requires the company VPN. "
                    "Personal devices may not be used to store Confidential or Restricted data.",
                ],
            ),
        ],
    ),
    "acme_travel_policy.pdf": (
        "Acme Corp Travel and Expense Policy (fictional sample)",
        [
            (
                "Booking Travel",
                [
                    "All business travel must be booked through the company travel portal at least 14 days before departure. "
                    "Economy class is required for flights under 6 hours.",
                ],
            ),
            (
                "Hotels and Meals",
                [
                    "The hotel limit is 180 USD per night in major cities and 130 USD elsewhere. "
                    "The daily meal allowance is 60 USD, and alcohol is not reimbursable.",
                ],
            ),
            (
                "Expense Claims",
                [
                    "Expense reports must be submitted within 30 days of the trip with itemized receipts for every expense over 25 USD. "
                    "Claims submitted later than 60 days will not be reimbursed.",
                ],
            ),
        ],
    ),
}


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for filename, (title, sections) in DOCS.items():
        story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
        for i, (heading, paras) in enumerate(sections):
            if i:
                story.append(PageBreak())  # one section per page -> exact page numbers
            story.append(Paragraph(heading, styles["Heading1"]))
            story += [Paragraph(p, styles["BodyText"]) for p in paras]
            story.append(Spacer(1, 8))
        SimpleDocTemplate(str(OUT / filename), pagesize=A4, title=title).build(story)
        print("wrote", OUT / filename)


if __name__ == "__main__":
    build()
