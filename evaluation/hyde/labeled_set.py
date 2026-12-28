# (question, expected doc_ids, category). Empty expected = unanswerable from the corpus.
# lay = everyday wording, policy = uses the documents' terms, multi = needs two policies,
# short = a few words only (embeds weakly).
LABELED = [
    # --- policy-style wording ---
    ("What happens if a business account signatory's authority cannot be verified?", ["KYC-002"], "policy"),
    ("How long does a customer complaint acknowledgement take?", ["CMP-001"], "policy"),
    ("What happens if a closed complaint record is under an active legal hold?", ["REC-001"], "policy"),
    ("Who must approve temporary privileged access to an internal application?", ["IAM-001"], "policy"),
    ("When does a temporary privileged access grant expire?", ["IAM-001"], "policy"),
    ("Within what time must the security duty officer be notified of suspected exposure of a Restricted document?", ["SEC-001"], "policy"),
    ("What are the three data classifications?", ["DAT-001"], "policy"),
    ("What approvals are needed before live data is shared with a vendor that processes Restricted information?", ["VEN-001"], "policy"),
    ("When must an unresolved transaction monitoring alert be forwarded to Financial Crime Review?", ["AML-001"], "policy"),
    ("Who can perform the manual review of a declined personal loan application?", ["CRD-001"], "policy"),
    ("How long are closed complaint case records retained?", ["REC-001"], "policy"),
    ("When is the backup complaint register activated?", ["BCP-001"], "policy"),
    ("What three items must be verified before a business account is activated?", ["KYC-002"], "policy"),
    # --- everyday wording ---
    ("A customer emailed to moan about us. How fast do we have to get back to them?", ["CMP-001"], "lay"),
    ("Someone needs admin rights on an app for the afternoon. Who signs off?", ["IAM-001"], "lay"),
    ("I think a confidential file got leaked. Who do I call and how quickly?", ["SEC-001"], "lay"),
    ("Where am I allowed to save spreadsheets with customers' ID details?", ["DAT-001"], "lay"),
    ("We want to try out a new supplier before the checks are finished. Can we?", ["VEN-001"], "lay"),
    ("A payment looks dodgy and I can't clear it. What next?", ["AML-001"], "lay"),
    ("Can the person who turned down a loan also be the one who re-checks it?", ["CRD-001"], "lay"),
    ("When can we bin old complaint files?", ["REC-001"], "lay"),
    ("A company wants an account but we can't confirm the director is allowed to sign. What do we do?", ["KYC-002"], "lay"),
    ("The fraud alerts queue is down. Who do I tell?", ["AML-001"], "lay"),
    ("The queue for fraud alerts is unavailable. Who should be notified?", ["AML-001"], "lay"),
    # --- needs two policies ---
    ("The complaint portal has been down for 35 minutes. Where should staff record a new complaint and when is acknowledgement due?", ["BCP-001", "CMP-001"], "multi"),
    ("Does a portal outage give us extra time to acknowledge complaints?", ["BCP-001", "CMP-001"], "multi"),
    ("A vendor will store files containing customer identity records. What classification applies and what review is needed?", ["DAT-001", "VEN-001"], "multi"),
    ("A Restricted document may have been exposed. How fast must we report it, and what makes a document Restricted?", ["SEC-001", "DAT-001"], "multi"),
    ("After a complaint is resolved, how long do we keep it and how quickly should it have been acknowledged?", ["REC-001", "CMP-001"], "multi"),
    ("A complaint involves an employee's conflict of interest. Where does it go and how long is the record kept after closure?", ["CMP-001", "REC-001"], "multi"),
    # --- very short questions ---
    ("When is the backup register used?", ["BCP-001"], "short"),
    ("Portal down, what now?", ["BCP-001"], "short"),
    ("Restricted file storage?", ["DAT-001"], "short"),
    ("Legal hold rules?", ["REC-001"], "short"),
    ("How many employees approve admin rights?", ["IAM-001"], "short"),
    # --- not answerable from the corpus ---
    ("How long must loan records be retained?", [], "unanswerable"),
    ("What is the maximum overdraft limit for personal accounts?", [], "unanswerable"),
    ("How many days of annual leave do employees get?", [], "unanswerable"),
    ("What is the interest rate on the standard personal loan?", [], "unanswerable"),
    ("How often must passwords be changed?", [], "unanswerable"),
    ("What is the late payment fee on credit cards?", [], "unanswerable"),
    ("How long are payment records retained?", [], "unanswerable"),
    ("What is the threshold amount for filing a suspicious activity report with the regulator?", [], "unanswerable"),
    ("What is the expense reimbursement limit for client dinners?", [], "unanswerable"),
    ("Which countries are on the sanctions list?", [], "unanswerable"),
    ("What is the dress code for branch staff?", [], "unanswerable"),
    ("Dress code?", [], "unanswerable"),
    ("Overdraft limit?", [], "unanswerable"),
    ("Annual leave?", [], "unanswerable"),
    ("Loan interest rate?", [], "unanswerable"),
]

# Two-turn conversations for contextual retrieval + memory: (first question, follow-up, expected doc for follow-up).
# The follow-up only makes sense with the first turn's context.
CONVERSATIONS = [
    ("How long are closed complaint records kept?", "And what if there's a legal hold on one?", ["REC-001"]),
    ("Who must approve temporary privileged access?", "How long does it last?", ["IAM-001"]),
    ("When is the backup complaint register activated?", "Does that change the acknowledgement deadline?", ["BCP-001", "CMP-001"]),
    ("What are the three data classifications?", "Where must the most sensitive ones be stored?", ["DAT-001"]),
    ("What must happen before live data goes to a vendor?", "Can they run a pilot meanwhile?", ["VEN-001"]),
]

# Multimodal: answers live in FEE-101's table or OPS-102's chart (data/multimodal/, see make_corpus.py).
# (question, expected doc, text the answer must contain, modality the answer comes from)
MULTIMODAL = [
    ("What is the late payment fee?", "FEE-101", "25", "table"),
    ("Is there a waiver for the card replacement fee?", "FEE-101", "free", "table"),
    ("Who is exempt from the paper statement fee?", "FEE-101", "70", "table"),
    ("Which quarter had the most complaints?", "OPS-102", "Q3", "image"),
    ("How many complaints were received in Q2?", "OPS-102", "315", "image"),
    ("Did any quarter trigger a root-cause review?", "OPS-102", "Q3", "image"),
]
