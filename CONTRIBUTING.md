# Contributing to Lumine 2 SPX Edition

Contributions, bug reports, benchmarks and cross-platform experiments are welcome. In particular, independent ports and operator/kernel improvements are welcome. Please describe your hardware, software versions, reproducible results and known limitations where applicable.

## Contribution agreement

For original contributions intended to be formally accepted into Stellaria-owned components, especially the SPX community operator/kernel pack or code intended for future AGPL/SCL dual licensing, maintainers must confirm the applicable contributor rights and arrange a valid agreement with the actual rights holder before formal acceptance. See the [Stellaria Contributor License Agreement 1.0 (SCLA)](CLA.md), currently a legal-review draft, and the [official licensing page](https://stellaria-studio.com/license.html#cla). A PR, GitHub account, checkbox or discussion alone is not a signed agreement or a copyright assignment. Do not post identity documents or private signing records in public issues or PRs; contact the maintainers for the appropriate process. No automated CLA signing or merge check is asserted by this guide.

Bug reports, ideas, technical discussions and independent work not submitted and formally accepted as contributions are not treated as copyright transfers. The agreement does not purport to retroactively acquire historical contributions or third-party rights. Please disclose any employer, school, collaborator, third-party, existing-license or material AI-assisted provenance constraints relevant to a contribution, and confirm that you have permission to submit it. The actual signed agreement and acceptance record determine the rights granted or transferred.

## License boundaries

- Desktop launcher, overlay, published C ABI headers and adapters: [Apache-2.0](LICENSE).
- Stellaria-authored standalone SPX projection source, including source corresponding to sealed kernels: [AGPL-3.0-or-later](standalone/packed-projection/LICENSE); a separate written SCL agreement may be available. See the [community pack](standalone/packed-projection/community/README.md) for scope.
- Separately distributed proprietary BasicX Technical Preview SDK binaries: [SCL-TP 1.0](licenses/SCL-TP-1.0.txt), as described in the [SDK binary notice](SDK-BINARY-NOTICE.md).
- Original Lumine 2 and other third-party components keep their applicable licenses and notices. See [NOTICE.md](NOTICE.md). Do not submit material you cannot lawfully share or relicense, and do not assume a CLA changes upstream terms.

SCL and CLA are distinct from the software licenses above. See the [official SCL/CLA texts](https://stellaria-studio.com/license.html). Their current legal-review draft status does not alter existing AGPL, Apache or SCL-TP grants. A commercial license requires separate valid agreement.

## Pull requests

Include the intended component, changes, relevant tests and known limitations. Identify third-party source and its license; note any changes to licensing or notices. Maintainers review the contribution and relevant rights before acceptance. Do not claim unverified hardware support or end-to-end performance based only on compilation or microbenchmarks.
