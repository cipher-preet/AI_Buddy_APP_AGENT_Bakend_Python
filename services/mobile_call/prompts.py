EXTRACT_BACKGROUND = """Use the mobile call extraction policy on the transcript below.
Calendar metadata anchors spoken relative references only. It is not evidence of a deadline.
Machine reminder times are interpreted in the supplied reminder time zone. If the speaker specifies another zone, preserve it in the follow-up and only normalize a reminder when the conversion is unambiguous."""

CONSOLIDATE_BACKGROUND = """The partials are in call order. Apply the mobile call consolidation policy and retain each distinct supported item."""

ROLLUP_BACKGROUND = """Apply the mobile call rollup policy. The supplied call may be processed out of chronological order."""
