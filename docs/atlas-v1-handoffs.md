# athena Atlas v1 release handoffs

Atlas audited [`f0cea866`](https://github.com/ryancinsight/athena/commit/f0cea866f3816cc18a401e42dff5c2ff7a82ace7) on 2026-12-02. Default [`925cf89d`](https://github.com/ryancinsight/athena/commit/925cf89d983b52a818803c8afff909766172b690) is a separate candidate (Merge pull request #210 from ryancinsight/test/athena-minres-closed-space). Compare its manifest changes before moving Atlas. Start with **Core 0.4.x and adapters 0.5.x** and choose exact package candidate numbers through the local release plan.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F01, F06, F08**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F07**. Verify actual applications with Electra GMRES, Harmonia/Ares residual and CFDrs/Kwavers solver replay. Stage incompatible trait changes on the consuming adapter line.

## Release checklist

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for lSQR scaling, MINRES breakdown and rectangular operator contracts.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.2.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Eunomia subnormal integer powers and scalar layout at the Rust floor (F01). |
| [v0.3.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Leto sparse storage and pivot/permutation correctness with bounded memory (F06). |
| [v0.3.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Athena LSQR/MINRES and rectangular operator contracts on the selected numerical cohort (F07). |
| [v0.3.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Hephaestus core/host queue, ownership and adapter contracts (F08). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`athena-core`](https://github.com/ryancinsight/athena/blob/f0cea866f3816cc18a401e42dff5c2ff7a82ace7/crates/athena-core/Cargo.toml) | 0.4.0 | publish permitted by manifest | — |
| [`athena-hephaestus`](https://github.com/ryancinsight/athena/blob/f0cea866f3816cc18a401e42dff5c2ff7a82ace7/crates/athena-hephaestus/Cargo.toml) | 0.5.0 | publish permitted by manifest | `athena-core` |
| [`athena-krylov`](https://github.com/ryancinsight/athena/blob/f0cea866f3816cc18a401e42dff5c2ff7a82ace7/crates/athena/Cargo.toml) | 0.5.0 | publish permitted by manifest | `athena-core` |
| [`athena-leto`](https://github.com/ryancinsight/athena/blob/f0cea866f3816cc18a401e42dff5c2ff7a82ace7/crates/athena-leto/Cargo.toml) | 0.5.0 | publish permitted by manifest | `athena-core` |
