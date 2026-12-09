# Microsoft Sentinel and KQL for detection engineering

Microsoft Sentinel is a cloud SIEM built on a Log Analytics workspace. Every
telemetry source writes into a table, and every detection is a KQL query over
those tables. The tables that matter most in a Microsoft estate are SigninLogs
for Entra ID authentication, SecurityEvent for Windows security log forwarding,
DeviceProcessEvents and DeviceNetworkEvents for Defender telemetry, and
AuditLogs for administrative changes.

## KQL operators worth memorising

where filters rows and is almost always the first operator because it pushes
the time and column predicates down. summarize aggregates: summarize count() by
UserPrincipalName groups rows and returns one row per user, and bin(TimeGenerated,
1h) buckets a time column into hourly slots. project selects columns and drops
the rest, which cuts the payload after aggregation. extend adds a computed
column without removing anything. join merges two result sets on a key and
defaults to an inner join, so a leftouter join must be stated explicitly.

mv-expand turns a dynamic array column into one row per element, which is how
you flatten a list of IP addresses or a list of alert entities. take limits rows
for a quick look; limit does the same but is a client-side cap. KQL reads
left to right, so a filter placed after a join filters the joined result, not
the input, and that ordering mistake is the most common cause of a slow query.

## Analytic rules

An analytics rule wraps a query with a schedule, a severity and an entity
mapping. The schedule sets how often the query runs and how far back it looks.
Entity mapping tells Sentinel which columns are accounts, hosts, IP addresses or
file hashes so incidents correlate across sources and the investigation graph
can draw edges. A rule without entity mapping still fires but produces incidents
that cannot be pivoted on.

Near-real-time rules run every minute and are capped in query complexity, so they
suit high-fidelity signals only. Scheduled rules handle everything else.

## Tuning

A detection that fires a hundred times a day is not a detection, it is noise,
and the analysts who receive it learn to close it without reading. Tune by
measuring true positives against total alerts over a week, then either narrow
the query or add an exception list. Track the ratio per rule, not per tenant,
because one noisy rule hides nine good ones in the aggregate.

Suppression settings on a rule hide repeats of the same alert after the first
one, which lowers alert fatigue but also hides a genuine second event, so
suppression belongs on rules whose trigger is already deduplicated in the query.
