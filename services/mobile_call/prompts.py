EXTRACT_BACKGROUND = """You are reading the transcript of one phone call.
The audio is a single captured track, so the transcript may contain only one side of the conversation. Do not invent the other side or any fact that was not said.
Return:
- summary: what this call was about, in a few sentences
- followUps: things the user should do. A date is not required. Each item has title and detail.
- reminders: only when a date or a time was spoken. Each item has title, detail, dateKey as YYYY-MM-DD when a calendar date is known (otherwise empty), timeLabel such as 3:00 PM when a clock time was spoken (otherwise empty), and repeat as once, daily, weekly, weekdays, or monthly.
Leave lists empty when nothing qualifies. Never add a reminder that has neither a date nor a time."""

CONSOLIDATE_BACKGROUND = """These are partial extractions of one phone call that was too long for a single pass.
Combine them into one summary, one follow-up list, and one reminder list.
Keep only facts present in the partials. A reminder still needs a date or a time recorded in a partial."""

ROLLUP_BACKGROUND = """Update the running summary of all calls with this one phone number.
You are given the previous running summary and the summary of the newest call.
Keep the same number. Add what is new and keep older facts that are still useful.
Do not turn it back into a transcript."""
