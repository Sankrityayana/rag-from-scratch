# Incident response: the lifecycle

The NIST SP 800-61 lifecycle has four phases and they run in order: preparation,
detection and analysis, containment eradication and recovery, and post-incident
activity. Preparation is the first phase and the only one that happens before an
incident exists. It covers the playbooks, the contact tree, the logging that
makes detection possible and the authority to isolate a machine at three in the
morning.

## Detection and analysis

The analyst confirms that an alert represents real activity, establishes scope,
and decides severity. Scope is the hard part: one compromised laptop is an
incident, the same laptop holding a domain administrator token is a different
incident with a different response. Document the timeline as you go, because the
post-incident review depends on timestamps that are cheap to record now and
impossible to reconstruct later.

## Containment, eradication, recovery

Containment stops the spread. Short-term containment is immediate and often
crude, such as network isolation or disabling an account. Long-term containment
buys time to rebuild properly, such as a cleaned host brought back on a
segmented VLAN. Eradication removes the cause: the malware, the persistence
mechanism, the credential the attacker created. Recovery restores normal
service and watches for the attacker returning.

The distinction that gets muddled in practice: containment is about stopping
spread, eradication is about removing the foothold. Isolating a host contains
without eradicating, and the attacker is still inside when the host comes back
online. That is why recovery is verified against the original indicators rather
than against the absence of new alerts.

## Post-incident activity

Lessons learned is the last phase and the one most often skipped. It asks what
happened, how well the response worked, and what would have made detection
faster. The output is not a document, it is changes: a new detection rule, a
logging gap closed, a playbook step that was wrong under pressure.

## Tiers in a security operations centre

Tier 1 triages alerts, closes the false positives and escalates what is real.
Tier 2 investigates escalated incidents, scopes them and drives containment.
Tier 3 handles hunting, detection engineering and the hard cases. The handover
between tiers is where incidents stall, so the escalation note has to carry the
evidence, not a summary of the analyst's opinion.
