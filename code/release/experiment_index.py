from pathlib import Path
import csv,re,json

root=Path(__file__).resolve().parents[2]
if not (root/'manuscript/sciadv-supplementary.tex').exists():
    raise SystemExit("manuscript/ is not included in this package; experiment_index requires the SI sources.")
out=root/'outputs/audit'
out.mkdir(exist_ok=True,parents=True)
docs=root/'docs'
mapping=(docs/'PAPER_RELEASE_MAP.md').read_text(encoding='utf8')
rows=[]
for line in mapping.splitlines():
    if not line.startswith('| '):
        continue
    cells=[c.strip() for c in line.strip('|').split('|')]
    if not re.match(r'^(Table [12] |Fig\. |S\d+ )',cells[0]):
        continue
    item=cells[0].split(' (')[0]
    if item in [r['item'] for r in rows]:
        continue
    paths=[]
    for ref in re.findall(r'`([^`]+)`',line):
        name=ref.split(':')[0]
        if not name.endswith(('.py','.csv','.parquet','.json','.pdf')):
            continue
        if any(ch in name for ch in '*?'):
            hits=[p for base in (root,root/'outputs/peerreview_response',root/'outputs/nature_energy',
                                 root/'outputs/tables',root/'data/benchmarks')
                  for p in base.glob(name) if p.is_file()]
            if hits:
                paths.extend(sorted(p.relative_to(root).as_posix() for p in hits))
            else:
                paths.append('MISSING '+name)
            continue
        options=[root/name,root/'code'/name,root/'code/v25'/name,root/'data/archive'/name,root/'data/benchmarks'/name,root/'outputs/tables'/name,root/'outputs/figures/manuscript'/name,root/'outputs/peerreview_response'/name,root/'outputs/nature_energy'/name]
        found=next((p for p in options if p.is_file()),None)
        paths.append(found.relative_to(root).as_posix() if found else 'MISSING '+name)
    status='rendered from release inputs; original analysis unverified'
    if item in ['S2','S3','S4','S6','S8','S9','S11','S12','S14','S15']:
        status='archival or mixed; original fit not rerun'
    if item in ['Table 1','Fig. 3','Fig. 6','Fig. S1','S7','S10','S18']:
        paths+=['code/v25/strict_probes.py','code/v25/check_strict.py','data/probes_v25/']
        status='strict two-probe evaluation rerun; other columns separate'
    if item in ['S20','S21']:
        status='simulation or blind analysis rerun from supplied inputs'
    if item=='S1':
        status='analytical definitions'
    if item.startswith('S') and item[1:].isdigit():
        paths.append('manuscript/sciadv-supplementary.tex')
        if item not in ['S1','S6','S8','S9','S15']:
            paths.append('code/release/paper_tables.py')
    if item in ['Table 1','S7']:
        paths.append('code/release/v25_tables.py')
    if item in ["S6","S8","S9","S15"]:
        tex=(root/"manuscript/sciadv-supplementary.tex").read_text(encoding="utf8")
        tables=re.findall(r"\\begin\{table\}.*?\\end\{table\}",tex,re.S)
        assert len(tables)==31
        dest=out/(item+"_reported_rows.csv")
        with dest.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["source","reported_tex_row"])
            for row in tables[int(item[1:])-1].splitlines():
                if " & " in row:
                    w.writerow(["manuscript transcription only",row])
        paths.extend([dest.relative_to(root).as_posix(),"code/release/experiment_index.py"])
    if item in ["S5","S13","S17"]:
        paths.append("code/v25/run_v25_supp_experiments.py")
    if item in ["S4","S10","S16","S18","Fig. 3","S7"]:
        paths.append("code/v25/run_v25_figs2_to_5.py")
    if item in ["Table 2","Fig. 6","S19","S22","S7"]:
        paths.extend(["code/v25/run_v25_fig6_fig7c.py","data/benchmarks/v25_fig6_fig7c_results.json"])
    if item in ["Table 1","S23","Fig. S1"]:
        paths.append("data/benchmarks/v25_full_benchmark.json")
    if item in ["Fig. 2","Fig. 3","Fig. 4","Fig. 5","S18"]:
        paths.append("data/benchmarks/v25_figs2_to_5_results.json")
    if item.startswith("Fig. ") and item[5:] in list("123456"):
        paths.append("assets/figure_data/")
    if item in ["Table 1","S7"]:
        paths.append("code/release/check_paper.py")
    if item in ['S2','S3','S11','S14']:
        paths.extend(['code/release/replay_corpus.py','assets/figure_data/corpus_curves.parquet','outputs/replay/s2_curve_fits.csv'])
        status={'S2':'direct curve log-log fits and published morphology labels',
                'S3':'re-estimated controls, clustered regression and within-family checks',
                'S11':'DOI bootstrap and two fits replayed; descriptive counts from curve records',
                'S14':'six fixed thresholds refit; Debye rows and median columns archival'}[item]
    if item in ['S3','S11']:
        paths.extend(['outputs/replay/s3_controls.csv','outputs/replay/cluster_replay.json'])
    if item=='S11':
        paths.extend(['code/release/replay_doi.py','outputs/replay/s11_doi_bootstrap.csv'])
    if item=='S14':
        paths.extend(['code/release/replay_transport.py','outputs/replay/s14_fits.csv','outputs/replay/s14_replay.csv'])
    if item in ['S5','S10','S13','S17']:
        paths.extend(['code/v25/run_v25_supp_experiments.py','data/probes_v25/','data/public/','models/v25_locked.joblib','data/benchmarks/v25_supp_results.json'])
        status='recomputed; S17 timing is host-specific'
    if item in ['Fig. 2','Fig. 3','Fig. 4','Fig. 5','Fig. 6','Fig. 7','Table 2','S16','S19','S22']:
        paths.extend(['code/release/replay_panels.py','outputs/replay/','data/probes_v25/'])
        status='panel analyses replayed; artwork and archival annotations separately sourced'
    if item in ['S6','S8','S9','S15','S12','S4']:
        paths.append('data/archive/')
    if item=='S23':
        paths.extend(['code/v25/refit_s23.py','outputs/replay/s23_comparison.csv','code/v25/v25_finalize_and_benchmark.py','models/v25_locked.joblib','data/public/','outputs/replay/s23_refit.json'])
        status='refit four controls against locked V25; see s23_comparison.csv'
    if item=="S6":
        status="paired V25 analysis rerun on electrical subset, prototype claim retired"
        paths.extend(["code/v25/paired_s6.py","outputs/tables/table_s6_paired.csv","outputs/replay/s6_corrections.npz","data/public/","data/probes_v25/"])
    if item in ["S8","S9","S15"]:
        paths.extend(["code/release/archive_cells.py","outputs/audit/archival_cell_links.csv"])
        status="prototype estimates checked against original JSON; no original training replay"
    if item in ["S2","S11","S14","S23","S5","S10","S13","S17","S16","S22","S19","Table 2"]:
        paths.extend(["code/release/compare_replay.py","outputs/replay/numeric_replay.csv"])
    if item in ["S4","S12"]:
        paths.extend(["code/v25/replay_dimension.py","outputs/replay/s4_s12_grid.csv","outputs/replay/s12_components.npz","outputs/replay/s12_refit.csv","outputs/replay/s4_refit.csv"])
        status="S12 held-out PCA replay on locked grids" if item=="S12" else "V25 coefficients and four grids regenerated; prototype row frozen"
    if item=="S6":
        paths.extend(p.relative_to(root).as_posix() for p in (root/"outputs/replay").glob("s6_*.parquet"))
    if item=="S1":
        paths.append("code/v25/train_v25_final.py")
    if item=="S3":
        paths.append("data/benchmarks/cluster_replay.json")
    if item=="S4":
        status="ten-basis rows and grids recomputed; 16-basis archive summary on 3670 curves"
    if item in ("S8","S9","S15"):
        paths.append("data/archive/p0_results.json")
    if item in ("S2","S3","S11"):
        paths.append("assets/figure_data/corpus_curves.parquet")
    if item=="S17":
        paths.append("data/archive/latency_prior.json")
    bad=[x for x in paths if not (root/x).exists()]
    if bad:
        raise FileNotFoundError((item,bad))
    rows.append(dict(item=item,scope=status,files=' | '.join(dict.fromkeys(paths)),description=cells[0]))
with (out/'experiment_index.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(len(rows),[r['item'] for r in rows if 'MISSING' in r['files']])
print([r['item'] for r in rows])
