# Access request templates

Two drafts. The first is the email that goes to TalkBank, sent by an
established researcher. The second is the short note asking that researcher to
send it, which is the step that usually stalls.

Fill every `[BRACKETED]` field. Do not send either one with placeholders left
in, and do not overstate affiliation or intent: the request turns on verifying
institutional status, so an inaccuracy is the one thing that can sink it
outright.

---

## 1. Email to TalkBank

Sent by the established researcher (faculty member, PI, or equivalent) from
their **institutional email address**. The address matters more than the
wording, since it is what verifies status.

**To:** talkbank@andrew.cmu.edu
**Subject:** DementiaBank controlled access request: [YOUR NAME], [INSTITUTION]

> Dear TalkBank team,
>
> I am writing to request controlled access to the DementiaBank English Pitt
> corpus, and to the ADReSS and ADReSSo challenge sets if they fall under the
> same request.
>
> **Institutional status.** I am [TITLE, e.g. Associate Professor] in
> [DEPARTMENT] at [INSTITUTION], writing from my institutional address
> ([EMAIL]). My faculty page is at [URL]. [If applicable: my ORCID is [ORCID].]
>
> **Purpose.** I am requesting access for research on automatic detection of
> cognitive impairment from spontaneous speech. Specifically, we are evaluating
> interpretable linguistic markers in Cookie Theft picture descriptions:
> Boston Diagnostic Aphasia Examination content-unit scoring, length-robust
> lexical diversity measures, propositional idea density, and transcript
> disfluency rates. Our interest is in whether clinically interpretable
> features match the performance of black-box text classifiers, and in whether
> baseline speech features predict subsequent rate of decline in participants
> with repeated visits.
>
> **Outputs.** Findings would be reported as [a student dissertation /
> a conference submission / an internal technical report]. Any publication will
> cite DementiaBank and the Pitt corpus as required, and will report aggregate
> results only, with no transcript excerpts beyond what the Ground Rules permit.
>
> [**Student access.** I would also like to request access for
> [STUDENT NAME], [STUDENT STATUS, e.g. MSc student] in [DEPARTMENT], who will
> carry out the analysis under my supervision. I understand student access is
> granted for a fixed period of less than one year, and I accept
> responsibility for their compliance with the Ground Rules. Their
> institutional email is [STUDENT EMAIL].]
>
> **Agreement.** I have read the TalkBank Ground Rules at
> <https://talkbank.org/0share/index.html> and agree to follow them. I
> understand that data will not be redistributed, will not be posted publicly,
> and will be used only for the research described above.
>
> Please let me know if you need any further information, or if the request
> should be filed through AdminView instead.
>
> With thanks,
> [FULL NAME]
> [TITLE], [DEPARTMENT]
> [INSTITUTION]
> [INSTITUTIONAL EMAIL]

### Notes on the draft

- **Keep the purpose paragraph specific.** A vague "for machine learning
  research" reads as a fishing request. Naming the actual measures shows the
  work is planned, which is the impression that gets a request approved quickly.
- **Do not promise a publication you are not planning.** Pick the honest option
  from the outputs list and delete the rest.
- **Drop the student paragraph** if the researcher is doing the work
  themselves, and keep it if they are not, since student access has to be
  requested explicitly rather than inferred.
- If you are yourself an established researcher, delete the student paragraph
  and send it as is.

---

## 2. Note asking a supervisor to send it

The realistic failure mode is not rejection, it is a supervisor who means to
get around to it. So make the ask small: one forwardable email, no decisions
required, everything already drafted.

> Subject: Quick ask: DementiaBank access request (draft attached)
>
> Hi [NAME],
>
> I am working on speech-based detection of cognitive impairment, using the
> Cookie Theft picture descriptions in DementiaBank. The analysis pipeline is
> already built and tested against synthetic transcripts in the same format, so
> the only thing blocking real results is data access.
>
> DementiaBank grants controlled access to established researchers rather than
> to students directly, and student access has to be requested by a supervisor
> for a fixed period under one year. So I cannot file this myself.
>
> I have drafted the request below so it needs nothing from you but a send from
> your institutional address, and a check that you are happy with how I have
> described the work. I have read the TalkBank Ground Rules and will follow
> them.
>
> [PASTE THE DRAFT FROM SECTION 1]
>
> Happy to change anything in it. If you would rather I narrow the scope or
> drop the progression-modelling part, just say and I will revise.
>
> Thanks,
> [YOUR NAME]

### Notes

- Lead with the fact that the pipeline already works. It converts the ask from
  "give me data for a project I might do" into "unblock a project that is
  otherwise finished waiting", which is a much easier yes.
- State plainly that you cannot file it yourself and why. Supervisors often
  assume the student can, and the request dies in that gap.
- Offer to narrow scope. It costs nothing and removes the main reason someone
  hesitates before putting their name on a data request.
- If you have no supervisor, the realistic routes are a faculty member whose
  course or lab touches speech, NLP or ageing, a co-author on a related
  project, or a clinical collaborator. The request is low cost for them, which
  is worth saying explicitly.
