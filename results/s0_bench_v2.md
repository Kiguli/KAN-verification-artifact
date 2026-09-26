# S0 -- benchmark release v2

Written 2026-09-24 14:42; `python benchmarks/export.py --v2`; wall 142.5 s; 26 instances.

## Gates

- **S0-a sha256**: PASS -- n=26, n_recorded=17, n_retrain=9, failures=[]
- **S0-b schema**: PASS -- failures={}
- **S0-c classification carries concrete queries**: PASS -- failures=[], n_cls=16
- **S0-d transcription equals owner rows**: PASS -- failures={}
- **S0-e reference re-run from released files**: PASS -- tol=1e-09, worst_absdiff=0.0, n=77, failures=[]

## Network identity

| instance | sha256 | recorded | seed | source | pass |
|---:|---:|---:|---:|---:|---:|
| e1-annulus-pwl | 2a92ba4c779d57c93c9ac801a5004a7ce428e6f5bd7efba5d34b7ad535b4b56e | 2a92ba4c779d57c93c9ac801a5004a7ce428e6f5bd7efba5d34b7ad535b4b56e | 0 | e13_crown.json kind=net query_set=E1 arm=pwl | True |
| e1-annulus-cubic | 26b4409f8010a8bfba4bc5745b270680daff406c3da2dfddd03220576d0aa08a | 26b4409f8010a8bfba4bc5745b270680daff406c3da2dfddd03220576d0aa08a | 0 | e13_crown.json kind=net query_set=E1 arm=cubic | True |
| cs1-barrier-pwl | 74d2d9f71557bfe2b8f2c3f44eb2d45544936c6aab575eec432d3b5488aff58b |  | 0 | e5_cs1_pendulum.json meta.nets[cs1-barrier/pwl] | True |
| cs1-barrier-cubic | f22c9f89ed76d47eee6ed983eac4ded8c7062556ecf9158e85e1d71e22c3f62d | f22c9f89ed76d47eee6ed983eac4ded8c7062556ecf9158e85e1d71e22c3f62d | 1 | e13_crown.json kind=net query_set=B2 case=cs1-barrier | True |
| cs1-ctrl-pwl | f75817ba3e87fea9dd42715e837580e77afb01237d5e57f9c4195aaf7bcd9f67 |  | 0 | e5_cs1_pendulum.json meta.nets[cs1-ctrl/pwl] | True |
| cs1-ctrl-cubic | b14555d32bfa062878014a52fdb2b4f57d3e5edbdb084f000fcefe48bbbc4a1d | b14555d32bfa062878014a52fdb2b4f57d3e5edbdb084f000fcefe48bbbc4a1d | 0 | e13_crown.json kind=net query_set=B2 case=cs1-ctrl | True |
| cs2-toy-pwl | 7c10228d294d3fbf64ab03c349840026fd4ab682c1058dadb48216ea426189cf |  | 0 | e5_cs2_toy.json meta.nets[pwl G=16] | True |
| cs2-toy-cubic | a336295706dcb8ac5fa069191982103e03da5e0b07428d59370d6059b4b7a745 | a336295706dcb8ac5fa069191982103e03da5e0b07428d59370d6059b4b7a745 | 2 | e13_crown.json kind=net query_set=B3 case=cs2-toy | True |
| cs3-lv-pwl | 5886c0afebef8e771445d3f824f8e8ffca7dd6054f754c1c890f380ddfd24d6e | 5886c0afebef8e771445d3f824f8e8ffca7dd6054f754c1c890f380ddfd24d6e | 2 | e14_reachtube.json kind=net arm=pwl | True |
| cs3-lv-cubic | a6939763435612d200bfba08fa27f81f55b2c68f7194dae354682175b9f12db6 | a6939763435612d200bfba08fa27f81f55b2c68f7194dae354682175b9f12db6 | 0 | e14_reachtube.json kind=net arm=cubic | True |
| cs4-feynman-pwl | cafecfc35fff0858323b4b6e5d5c89ceb5908125e97dcdb61f4eeab5611c117d |  | 1 | e5_cs4_feynman.json meta.nets[cs4-feynman/pwl] | True |
| cs4-feynman-cubic | 4469231a069f4a8b9a16001eea96274eede453fa93129cf67430cb7f5f24487e |  | 1 | e5_cs4_feynman.json meta.nets[cs4-feynman/cubic] | True |
| cs5-moons-pwl | 92ef2015977d3822c3d8d4cf9d49fb7ef116232755f323c34a20e792d4f8cc75 |  | 0 | e5_cs5_tabular.json meta.nets[moons/pwl] | True |
| cs5-moons-cubic | 2ba5a2a6f010503ce308e8c0e548e5dd177df14eb6d91a7a37951d215c3a3390 |  | 0 | e5_cs5_tabular.json meta.nets[moons/cubic] | True |
| cs5b-tab4-pwl | 4a60ab820c85314c5edc2118075b92c50d4c4deecb48aa50b349519d4dbc3bb6 |  | 0 | e5_cs5_tabular.json meta.nets[tab4/pwl] | True |
| cs5b-tab4-cubic | 64b9291585f79076848bccdaab8f3ae2511e7adbaf90f9def64a918d388673a9 |  | 0 | e5_cs5_tabular.json meta.nets[tab4/cubic] | True |
| mnist-d1-cubic | b7d046a65b1e324969fe53bc35eb47e08fa8aca7712b9045000d5e1639e371af | b7d046a65b1e324969fe53bc35eb47e08fa8aca7712b9045000d5e1639e371af | 0 | e9_mnist.json kind=arm arm=cubic | True |
| mnist-d1-pwl | fad9b165a048659e4db12a273c3dd1d24b3a56579be37c4cf975d6a5d7044071 | fad9b165a048659e4db12a273c3dd1d24b3a56579be37c4cf975d6a5d7044071 | 0 | e9_mnist.json kind=arm arm=pwl | True |
| fashion-fckan-cubic | 142d275d4a6ee86ce454680c021b5d7d3adf69b55b84b817d6c96d88ef6c35e5 | 142d275d4a6ee86ce454680c021b5d7d3adf69b55b84b817d6c96d88ef6c35e5 | 0 | e12a_fashion.json kind=arm | True |
| mnist-depth2-cubic | a2dc233508c4f64f4b87b0ac35ee41870a638704ba6859b7082189e00caba9ae | a2dc233508c4f64f4b87b0ac35ee41870a638704ba6859b7082189e00caba9ae | 0 | e12b_depth2.json meta.weights_sha256[B] | True |
| magic-pwl | ef8de27bfb3103e8d3ff20f26776d8a03b948ec76060c6b0bcfce889235ca8ec | ef8de27bfb3103e8d3ff20f26776d8a03b948ec76060c6b0bcfce889235ca8ec |  | e12c_tabular.json meta.weights_sha256[magic/pwl] | True |
| magic-cubic | 73bf1718373abc8f095347629f94071484542eee572310e90eb31e2da4b2da14 | 73bf1718373abc8f095347629f94071484542eee572310e90eb31e2da4b2da14 |  | e12c_tabular.json meta.weights_sha256[magic/cubic] | True |
| drybean-pwl | 3018e7e05fc098c13eb4044677fff749acb2e62393929d34e9eec1b453062532 | 3018e7e05fc098c13eb4044677fff749acb2e62393929d34e9eec1b453062532 |  | e12c_tabular.json meta.weights_sha256[drybean/pwl] | True |
| drybean-cubic | 7cb235fb6bfc1fc737217e2abfda4a29a35353985597c99248b2a19e189be64c | 7cb235fb6bfc1fc737217e2abfda4a29a35353985597c99248b2a19e189be64c |  | e12c_tabular.json meta.weights_sha256[drybean/cubic] | True |
| wdbc-pwl | 5f38e069c0cf5945c2ed428f4947394f141452cc7da8030dda1b449aaf4b4770 | 5f38e069c0cf5945c2ed428f4947394f141452cc7da8030dda1b449aaf4b4770 |  | e12c_tabular.json meta.weights_sha256[wdbc/pwl] | True |
| wdbc-cubic | 062561a73cb6f6f3082bd9ad57495157c8098d1e7c7ddfa7f3a6b1b76c8c9ce8 | 062561a73cb6f6f3082bd9ad57495157c8098d1e7c7ddfa7f3a6b1b76c8c9ce8 |  | e12c_tabular.json meta.weights_sha256[wdbc/cubic] | True |


## Transcription of the query sets

| instance | N | mismatch | source |
|---:|---:|---:|---:|
| e1-annulus-pwl | 660 | 0 | e1_exactness.json kind=query arm=pwl mode=exact |
| e1-annulus-cubic | 660 | 0 | e1_exactness.json kind=query arm=cubic mode=hybrid |
| cs1-barrier-pwl | 65 | 0 | e5_cs1_pendulum.json kind=box arm=pwl mode=exact |
| cs1-barrier-cubic | 65 | 0 | e5_cs1_pendulum.json kind=box arm=cubic mode=hybrid |
| cs1-ctrl-pwl | 64 | 0 | e5_cs1_pendulum.json kind=box arm=pwl mode=exact |
| cs1-ctrl-cubic | 64 | 0 | e5_cs1_pendulum.json kind=box arm=cubic mode=hybrid |
| cs2-toy-pwl | 36 | 0 | e5_cs2_toy.json kind=q1_box config=pwl G=16 / exact |
| cs2-toy-cubic | 36 | 0 | e5_cs2_toy.json kind=q1_box config=cubic G=5 / hybrid |
| cs3-lv-pwl | 21 | 0 | e5_cs3_lv.json kind=r1/r2 arm=pwl mode=exact (serialised outward-rounded to 6 decimals) |
| cs3-lv-cubic | 21 | 0 | e5_cs3_lv.json kind=r1/r2 arm=cubic mode=hybrid (serialised outward-rounded to 6 decimals) |
| cs4-feynman-pwl | 64 | 0 | e5_cs4_feynman.json kind=v1_box widths=[2,5,1] arm=pwl mode=exact |
| cs4-feynman-cubic | 64 | 0 | e5_cs4_feynman.json kind=v1_box widths=[2,5,1] arm=cubic mode=hybrid |
| cs5-moons-pwl | 500 | 0 | e5_cs5_tabular.json kind=query net=moons arm=pwl mode=exact |
| cs5-moons-cubic | 500 | 0 | e5_cs5_tabular.json kind=query net=moons arm=cubic mode=hybrid |
| cs5b-tab4-pwl | 120 | 0 | e5_cs5_tabular.json kind=query net=tab4 arm=pwl mode=exact |
| cs5b-tab4-cubic | 120 | 0 | e5_cs5_tabular.json kind=query net=tab4 arm=cubic mode=hybrid |
| mnist-d1-cubic | 200 | 0 | e9_mnist.json kind=query arm=cubic tighten=True |
| mnist-d1-pwl | 200 | 0 | e9_mnist.json kind=query arm=pwl tighten=True |
| fashion-fckan-cubic | 200 | 0 | e12a_fashion.json kind=query |
| mnist-depth2-cubic | 50 | 0 | e12b_depth2.json kind=query |
| magic-pwl | 160 | 0 | e12c_tabular.json kind=point dataset=magic arm=pwl (margin_at_cert where r_cert_pred is the query radius) |
| magic-cubic | 160 | 0 | e12c_tabular.json kind=point dataset=magic arm=cubic (margin_at_cert where r_cert_pred is the query radius) |
| drybean-pwl | 160 | 0 | e12c_tabular.json kind=point dataset=drybean arm=pwl (margin_at_cert where r_cert_pred is the query radius) |
| drybean-cubic | 160 | 0 | e12c_tabular.json kind=point dataset=drybean arm=cubic (margin_at_cert where r_cert_pred is the query radius) |
| wdbc-pwl | 160 | 0 | e12c_tabular.json kind=point dataset=wdbc arm=pwl (margin_at_cert where r_cert_pred is the query radius) |
| wdbc-cubic | 160 | 0 | e12c_tabular.json kind=point dataset=wdbc arm=cubic (margin_at_cert where r_cert_pred is the query radius) |


## Reference member re-run from the released files

| instance | query | mode | |diff| | pass |
|---:|---:|---:|---:|---:|
| e1-annulus-pwl | p0@0.02 | exact | 0.00e+00 | True |
| e1-annulus-pwl | p90@0.1 | exact | 0.00e+00 | True |
| e1-annulus-pwl | p59@0.3 | exact | 0.00e+00 | True |
| e1-annulus-cubic | p0@0.02 | hybrid | 0.00e+00 | True |
| e1-annulus-cubic | p90@0.1 | hybrid | 0.00e+00 | True |
| e1-annulus-cubic | p59@0.3 | hybrid | 0.00e+00 | True |
| cs1-barrier-pwl | P1-0 | exact | 0.00e+00 | True |
| cs1-barrier-pwl | P2-31 | exact | 0.00e+00 | True |
| cs1-barrier-pwl | P2-63 | exact | 0.00e+00 | True |
| cs1-barrier-cubic | P1-0 | hybrid | 0.00e+00 | True |
| cs1-barrier-cubic | P2-31 | hybrid | 0.00e+00 | True |
| cs1-barrier-cubic | P2-63 | hybrid | 0.00e+00 | True |
| cs1-ctrl-pwl | P3-0 | exact | 0.00e+00 | True |
| cs1-ctrl-pwl | P3-32 | exact | 0.00e+00 | True |
| cs1-ctrl-pwl | P3-63 | exact | 0.00e+00 | True |
| cs1-ctrl-cubic | P3-0 | hybrid | 0.00e+00 | True |
| cs1-ctrl-cubic | P3-32 | hybrid | 0.00e+00 | True |
| cs1-ctrl-cubic | P3-63 | hybrid | 0.00e+00 | True |
| cs2-toy-pwl | Q1-0 | exact | 0.00e+00 | True |
| cs2-toy-pwl | Q1-18 | exact | 0.00e+00 | True |
| cs2-toy-pwl | Q1-35 | exact | 0.00e+00 | True |
| cs2-toy-cubic | Q1-0 | hybrid | 0.00e+00 | True |
| cs2-toy-cubic | Q1-18 | hybrid | 0.00e+00 | True |
| cs2-toy-cubic | Q1-35 | hybrid | 0.00e+00 | True |
| cs3-lv-pwl | R1-0 | exact | 0.00e+00 | True |
| cs3-lv-pwl | R2-9 | exact | 0.00e+00 | True |
| cs3-lv-pwl | R2-19 | exact | 0.00e+00 | True |
| cs3-lv-cubic | R1-0 | hybrid | 0.00e+00 | True |
| cs3-lv-cubic | R2-9 | hybrid | 0.00e+00 | True |
| cs3-lv-cubic | R2-19 | hybrid | 0.00e+00 | True |
| cs4-feynman-pwl | V1-0 | exact | 0.00e+00 | True |
| cs4-feynman-pwl | V1-32 | exact | 0.00e+00 | True |
| cs4-feynman-pwl | V1-63 | exact | 0.00e+00 | True |
| cs4-feynman-cubic | V1-0 | hybrid | 0.00e+00 | True |
| cs4-feynman-cubic | V1-32 | hybrid | 0.00e+00 | True |
| cs4-feynman-cubic | V1-63 | hybrid | 0.00e+00 | True |
| cs5-moons-pwl | p0@0.02 | exact | 0.00e+00 | True |
| cs5-moons-pwl | p50@0.1 | exact | 0.00e+00 | True |
| cs5-moons-pwl | p99@0.2 | exact | 0.00e+00 | True |
| cs5-moons-cubic | p0@0.02 | hybrid | 0.00e+00 | True |
| cs5-moons-cubic | p50@0.1 | hybrid | 0.00e+00 | True |
| cs5-moons-cubic | p99@0.2 | hybrid | 0.00e+00 | True |
| cs5b-tab4-pwl | p0@0.01 | exact | 0.00e+00 | True |
| cs5b-tab4-pwl | p20@0.02 | exact | 0.00e+00 | True |
| cs5b-tab4-pwl | p39@0.05 | exact | 0.00e+00 | True |
| cs5b-tab4-cubic | p0@0.01 | hybrid | 0.00e+00 | True |
| cs5b-tab4-cubic | p20@0.02 | hybrid | 0.00e+00 | True |
| cs5b-tab4-cubic | p39@0.05 | hybrid | 0.00e+00 | True |
| mnist-d1-cubic | p0@0.00392156862745098 | approx | 0.00e+00 | True |
| mnist-d1-cubic | p0@0.01568627450980392 | approx | 0.00e+00 | True |
| mnist-d1-cubic | p49@0.03137254901960784 | approx | 0.00e+00 | True |
| mnist-d1-pwl | p0@0.00392156862745098 | approx | 0.00e+00 | True |
| mnist-d1-pwl | p0@0.01568627450980392 | approx | 0.00e+00 | True |
| mnist-d1-pwl | p49@0.03137254901960784 | approx | 0.00e+00 | True |
| fashion-fckan-cubic | p0@0.00392156862745098 | approx | 0.00e+00 | True |
| fashion-fckan-cubic | p0@0.01568627450980392 | approx | 0.00e+00 | True |
| fashion-fckan-cubic | p49@0.03137254901960784 | approx | 0.00e+00 | True |
| mnist-depth2-cubic | p0@0.00392156862745098 | approx | 0.00e+00 | True |
| mnist-depth2-cubic | p0@0.00784313725490196 | approx | 0.00e+00 | True |
| mnist-depth2-cubic | p24@0.00784313725490196 | approx | 0.00e+00 | True |
| magic-pwl | p20@0.01 | exact | 0.00e+00 | True |
| magic-pwl | p27@0.01 | exact | 0.00e+00 | True |
| magic-pwl | p34@0.01 | exact | 0.00e+00 | True |
| magic-cubic | p44@0.01 | hybrid | 0.00e+00 | True |
| magic-cubic | p49@0.01 | hybrid | 0.00e+00 | True |
| magic-cubic | p60@0.01 | hybrid | 0.00e+00 | True |
| drybean-pwl | p9@0.01 | exact | 0.00e+00 | True |
| drybean-pwl | p8@0.02 | exact | 0.00e+00 | True |
| drybean-pwl | p10@0.02 | exact | 0.00e+00 | True |
| drybean-cubic | p9@0.02 | hybrid | 0.00e+00 | True |
| drybean-cubic | p73@0.02 | hybrid | 0.00e+00 | True |
| wdbc-pwl | p0@0.02 | exact | 0.00e+00 | True |
| wdbc-pwl | p1@0.02 | exact | 0.00e+00 | True |
| wdbc-pwl | p2@0.02 | exact | 0.00e+00 | True |
| wdbc-cubic | p0@0.02 | hybrid | 0.00e+00 | True |
| wdbc-cubic | p1@0.02 | hybrid | 0.00e+00 | True |
| wdbc-cubic | p2@0.02 | hybrid | 0.00e+00 | True |

