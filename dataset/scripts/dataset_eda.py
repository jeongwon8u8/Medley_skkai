"""Read original local metadata and build subject-level and recording-level audit tables."""
import csv
from collections import Counter, defaultdict
from datetime import datetime
import io
import json
import math
import os
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from mat_header import read_header

NAMES = {'BrainLat':'brainlat','PD-EEG':'ds007526','Iowa':'ds004584'}
TARGET = 'Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2 PO7 CP1 CP2 P6'.split()
ALIAS = {'t3':'t7','t4':'t8','t5':'p7','t6':'p8'}
EXPECTED = dict(zip(NAMES, [14,113,100]))
UNKNOWN = 'Unknown'
MISSING = {'','n/a','na','nan','none','null','-','n/d'}
OUT = Path(os.environ['PD_EDA_OUTPUT']).resolve()
ROOT = Path(os.environ['PD_RAW_ROOT']).resolve()

def table(path):
    raw = path.read_bytes()
    try:
        s = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        s = raw.decode('cp1252')
    return [{k:v.strip() for k,v in row.items() if k is not None and v is not None}
            for row in csv.DictReader(io.StringIO(s), delimiter='\t' if path.suffix == '.tsv' else ',')]

def obj(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path and path.is_file() else {}

def csv_out(name, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/'tables'/f'{name}.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)

def present(x):
    return x is not None and str(x).strip().lower() not in MISSING

def number(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def moca(x):
    n = number(x)
    return int(n) if n is not None and 0 <= n <= 30 and n.is_integer() else None

def stats(a):
    if not len(a):
        return {k: UNKNOWN for k in ('mean','sd','min','q1','median','q3','iqr','max')}
    q1, med, q3 = np.quantile(a, [.25,.5,.75])
    vals = [np.mean(a),np.std(a,ddof=1) if len(a)>1 else UNKNOWN,min(a),q1,med,q3,q3-q1,max(a)]
    return {k:round(float(v),4) if v != UNKNOWN else v for k,v in zip(('mean','sd','min','q1','median','q3','iqr','max'),vals)}

def brain_record(stem):
    special = re.fullmatch(r's(\d+)_(AR|CH)_PD_reject',stem)
    if special:
        return special[1], 'PD', 'reject_' + special[2]
    named = re.search(r'sub-(\d+)_rs(-HEP)?_',stem)
    if named:
        return named[1], {'1':'HC','2':'FTD','3':'AD','4':'PD'}.get(named[1][0],UNKNOWN), 'rest_HEP' if named[2] else 'rest'
    ms = re.match(r'suj_(\d+)_(.*)',stem,re.I)
    return (ms[1], 'MS', 'rest' if ms[2]=='rs_eeg' else ms[2].split('_')[0]) if ms else (stem,UNKNOWN,UNKNOWN)

def brain_meta_id(x):
    return re.sub(r'^sub[-_]', '', x, flags=re.I)

def record_rows(dataset, root):
    for path in sorted(root.rglob('*.set')):
        if dataset == 'BrainLat':
            sid, group, task = brain_record(path.stem)
            session = 'Unknown'
        else:
            sid = path.stem.split('_')[0]
            group = UNKNOWN
            task = re.search(r'task-([^_]+)',path.stem)[1].lower()
            session = next((x for x in path.parts if x.startswith('ses-')), 'Implicit single session')
        try:
            header = read_header(path)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            header = dict(error=type(e).__name__,labels=[],coordinates=[])
        prefix = path.stem.removesuffix('_eeg')
        side = obj(path.with_suffix('.json'))
        channels = path.with_name(prefix+'_channels.tsv')
        channel_rows = table(channels) if channels.is_file() else []
        coords = path.with_name(prefix+'_electrodes.tsv')
        if dataset == 'PD-EEG':
            coords = path.with_name(sid+'_space-CapTrak_electrodes.tsv')
        coord_rows = table(coords) if coords.is_file() else []
        cs = obj(coords.with_name(coords.name.replace('electrodes.tsv','coordsystem.json')))
        labels = header['labels']
        duplicates = len(labels)-len(set(labels))
        valid = not header['error'] and all(labels) and not duplicates and len(labels) == header.get('channels')
        if not valid and not header['error']:
            reason = 'Header count / label mismatch'
        else:
            reason = header['error']
        side_hz = number(side.get('SamplingFrequency'))
        side_duration = number(side.get('RecordingDuration'))
        side_names = [r['name'] for r in channel_rows]
        side_reference = side.get('EEGReference')
        bad = {r['name'].lower() for r in channel_rows if r.get('status','').lower()=='bad'}
        available = {}
        for label in labels:
            norm = label.lower()
            if norm not in bad:
                available[ALIAS.get(norm,norm)] = label
        if dataset == 'BrainLat':
            # BioSemi A–D bank indices overlap syntactically with standard 10–20 labels.
            available = {}
        ref = side_reference if present(side_reference) else header.get('reference') or UNKNOWN
        reference_channel = ref.lower() if ref.lower() in {c.lower() for c in TARGET} else ''
        exact = {c:available[c.lower()] for c in TARGET if c.lower() in available and c.lower()!=reference_channel}
        yield dict(dataset=dataset, subject_id=sid, group=group, task=task, session=session,
                   file=str(path.relative_to(root)), valid=bool(valid), error=reason, labels=labels,
                   channels=header.get('channels'), hz=header.get('hz'), duration=header.get('duration'),
                   trials=header.get('trials'), header_reference=header.get('reference'),
                   reference=ref, storage=header.get('storage'), xyz=header.get('xyz'),
                   coords=header['coordinates'], side_coords=coord_rows,
                   coord_system=cs.get('EEGCoordinateSystem', 'EEGLAB XYZ' if header.get('xyz') else UNKNOWN),
                   coord_unit=cs.get('EEGCoordinateUnits',UNKNOWN),
                   units='/'.join(sorted({r['units'] for r in channel_rows if present(r.get('units'))})) or UNKNOWN,
                   line=side.get('PowerLineFrequency',UNKNOWN),
                   side_eeg=bool(side), side_channels=bool(channel_rows), side_coords_present=bool(coord_rows),
                   side_duration=side_duration,
                   duration_difference=(round(header['duration']-side_duration,4)
                                        if header.get('duration') is not None and side_duration is not None else None),
                   hz_match=side_hz==header.get('hz') if side_hz is not None else UNKNOWN,
                   label_match=labels==side_names if side_names else UNKNOWN,
                   reference_channel=reference_channel, exact=exact)

def source_data(dataset, root):
    if dataset != 'BrainLat':
        original = table(root/'participants.tsv')
        for row in original:
            if dataset == 'Iowa':
                label = row['GROUP'].upper()
                group = 'PD' if 'PD' in label else ('HC' if label in {'CONTROL','HC','CTRL','CONTROLS'} else label)
                row.update(_group=group,_moca=row['MOCA'],_age=row['AGE'],_sex=row['GENDER'])
            else:
                row.update(_group=row['group'].upper(),_moca=row['moca'],_age=row['age'],_sex=row['sex'])
        people = {r['participant_id']:r for r in original}
        sources = [('participants.tsv',original,'participant_id',obj(root/'participants.json'))]
        if dataset == 'PD-EEG':
            keys = {r['subject_id']:r['participant_id'] for r in original}
            for path in sorted((root/'sourcedata/clinical_data').glob('*.tsv')):
                a = table(path)
                col = 'Subject' if 'Subject' in a[0] else 'subject_id'
                for row in a:
                    row['_key'] = keys.get(row[col],'')
                sources.append((path.name,a,'_key',obj(root/'participants.json') if col=='subject_id' else {}))
        return people, sources, len(original)-len(people)

    dictionary = {r['Term']:{'Description':r.get('Definition',''), 'Levels':r.get('Code','')}
                  for r in table(root/'BrainLat_dataset_dictionary.csv')}
    sources = []
    patients = {}
    keys = defaultdict(set)
    for path in sorted(root.glob('Cognition_*_EEG_data.csv')):
        a = table(path)
        for row in a:
            eeg = brain_meta_id(row['id EEG'])
            g = row['diagnosis']
            group = 'HC' if g=='CN' else g
            key = row['id'] if g=='FTD' and present(row.get('id')) else eeg
            keys[eeg].add(key)
            row['_key'] = key
            patients[key] = dict(_group=group,_moca=row.get('moca_total'),_eeg=eeg)
        sources.append((path.name,a,'_key',dictionary))
    for path in sorted(root.glob('*_EEG_data.csv')):
        if path.name.startswith('Cognition'):
            continue
        a = table(path)
        for row in a:
            eeg = brain_meta_id(row.get('id EEG') or row.get('id_EEG') or '')
            found = keys.get(eeg,set())
            key = next(iter(found)) if len(found)==1 else ''
            row['_key'] = key
            if path.name.startswith('Demographics') and key:
                patients[key].update(_age=row.get('Age'),_sex={'0':'F','1':'M'}.get(row.get('sex')))
        sources.append((path.name,a,'_key',dictionary))
    return patients,sources,sum(len(s)>1 for s in keys.values())

def recording_aggregates(records):
    signatures = defaultdict(list)
    for r in records:
        key = (r['dataset'],r['task'],r['channels'],tuple(r['labels']),r['reference'],r['coord_system'],
               r['xyz'],r['coord_unit'],r['error'],r['units'],r['line'],r['hz'],r['storage'])
        signatures[key].append(r)
    results = []
    for key, rs in signatures.items():
        d, task, n, labels, ref, coord, xyz, coord_unit, err, units, line, hz, storage = key
        seconds = [r['duration'] for r in rs if r['duration'] is not None]
        diff = [r['duration_difference'] for r in rs if r['duration_difference'] is not None]
        results.append(dict(dataset=d,task=task,recordings=len(rs),
            distinct_recording_ids=len({r['subject_id'] for r in rs}), channels=n, labels=' '.join(labels),
            reference=ref,header_references='; '.join(sorted({str(r['header_reference']) for r in rs})),
            xyz_channels=xyz, coordinate_system=coord, coordinate_unit=coord_unit,
            device={'BrainLat':'BioSemi ActiveTwo (study protocol)','PD-EEG':'EGI GES 400','Iowa':'BrainVision'}[d],
            eye_condition={'BrainLat':'EC protocol, recording-level Unverified' if task in ('rest','rest_HEP','reject_AR','reject_CH') else UNKNOWN,
                           'PD-EEG':'EO' if task=='rest' else UNKNOWN,'Iowa':'EO'}[d],
            medication={'Iowa':'Usual levodopa per study; per-record Unverified', 'PD-EEG':'ON per study; per-record Unverified', 'BrainLat':UNKNOWN}[d],
            processing={'BrainLat':'Shared derivatives; exact pipeline varies/Unverified',
                        'PD-EEG':'BIDS DatasetType raw; acquisition/export history Unverified',
                        'Iowa':'EEGLAB export; processing provenance Unverified'}[d],
            hz=hz,units=units,line_hz=line,storage=storage,validation_error=err,
            **{f'duration_{k}_s':v for k,v in stats(seconds).items()},
            sidecar_duration_mismatches=sum(abs(v)>.01 for v in diff),
            sidecar_label_mismatches=sum(r['label_match'] is False for r in rs),
            sidecar_sampling_mismatches=sum(r['hz_match'] is False for r in rs),
            missing_eeg_json=sum(not r['side_eeg'] for r in rs),
            missing_channels_tsv=sum(not r['side_channels'] for r in rs),
            missing_electrodes_tsv=sum(not r['side_coords_present'] for r in rs)))
    return results

def coordinate_candidates(records):
    """Compare directions after fitting source electrodes to a named reference montage."""
    import mne
    from scipy.spatial.distance import cdist

    def xyz_map(montage):
        return mne.channels.make_standard_montage(montage).get_positions()['ch_pos']

    def directions(a):
        a = np.asarray(a)
        # Least-squares sphere center removes montage-specific origin offsets.
        center = np.linalg.lstsq(np.column_stack([2*a,np.ones(len(a))]),
                                 np.sum(a*a,axis=1),rcond=None)[0][:3]
        return (a-center)/np.linalg.norm(a-center,axis=1,keepdims=True)

    standard = xyz_map('colin27_1005')
    biosemi = xyz_map('biosemi128')
    out = []
    for dataset in NAMES:
        seen = Counter()
        candidates = {}
        for r in records:
            if r['dataset'] != dataset or r['task'] not in ('rest','reject_AR','reject_CH') or (dataset=='BrainLat' and r['group']!='PD'):
                continue
            if dataset=='BrainLat':
                raw = {q.get('labels'):tuple(number(q.get(k)) for k in 'XYZ') for q in r['coords']}
                template = biosemi
            else:
                raw = {q['name']:tuple(number(q.get(k)) for k in 'xyz') for q in r['side_coords']}
                template = standard
            raw = {k:v for k,v in raw.items() if all(x is not None for x in v)}
            pairs = sorted(set(raw)&set(template))
            if len(pairs)<20:
                continue
            signature = (tuple((k,raw[k]) for k in pairs),tuple(r['exact']))
            seen[signature]+=1
            if signature in candidates:
                continue
            obs = directions([raw[k] for k in pairs])
            if dataset=='BrainLat':
                ref = directions([template[k] for k in pairs])
            else:
                all_std = dict(zip(standard,directions(list(standard.values()))))
                ref = np.array([all_std[k] for k in pairs])
            u, _, vt = np.linalg.svd(obs.T @ ref)
            mapped = obs @ (u @ vt)
            fit = round(float(np.degrees(np.arccos(np.clip(np.sum(mapped*ref,axis=1),-1,1))).mean()),3)
            targets = dict(zip(standard,directions(list(standard.values()))))
            distances = cdist([targets[c] for c in TARGET],mapped)
            rows = []
            for i,c in enumerate(TARGET):
                if c in r['exact'] or (dataset=='Iowa' and c=='Pz'):
                    continue
                j=int(np.argmin(distances[i]))
                angle=float(np.degrees(2*np.arcsin(np.clip(distances[i,j]/2,0,1))))
                rows.append(dict(dataset=dataset,channel=c,nearest_recorded_label=pairs[j],
                                 angular_distance_deg=round(angle,3),anchor_fit_mean_deg=fit,
                                 scope='Approximate only, independent target signal unverified'))
            candidates[signature]=rows
        for signature,rows in candidates.items():
            out.extend(dict(row,recordings_with_coordinate_signature=seen[signature]) for row in rows)
    return out


FEATURES = [
    ('Age','Age (non-PD tables)','age','AGE','Core candidate','Age at testing documented in PD-EEG; verify assessment time and units in Iowa and PD BrainLat'),
    ('Sex / Gender','sex (non-PD tables)','sex','GENDER','Core candidate','F/M codes can be aligned for observed values; biological sex vs gender wording differs'),
    ('Education','years_education (non-PD tables)','Absent','Absent','Extended','Years in dictionary; PD availability and MoCA education correction Unknown'),
    ('Disease duration','Unknown','disease_duration','Absent','Extended','Months since PD diagnosis in PD-EEG'),
    ('UPDRS / MDS-UPDRS','Unknown','updrs_total; updrs_part_iii; item table','UPDRS','Excluded from shared schema pending verification','Iowa local field does not identify scale revision or part; verify before any shared use'),
    ('Hoehn & Yahr','Unknown','Inclusion criterion only','Absent','Extended pending source','Stage criterion is documented; individual field not found'),
    ('LEDD','Unknown','ledd','Absent','Extended','mg in dictionary; daily dose per description; follow-up values excluded'),
    ('Medication status','Unknown','ON per study protocol','Study protocol only','Extended pending source','Iowa usual levodopa is a cohort protocol; LEDD does not identify EEG medication condition'),
    ('Depression','Unknown','MDS-UPDRS item 1.3; item meaning to verify against instrument','Absent','Extended','Item-level symptom and dedicated depression scale have distinct meanings'),
    ('Motor phenotype / handedness','laterality (non-PD tables)','pigd_score; td_score','Absent','Extended','Distinct constructs with no shared mapping'),
    ('MoCA and derived group','moca_total; moca_* (non-PD tables)','moca; follow-up moca','MOCA','Excluded','Outcome, subscales and any separately introduced MoCA-derived cognitive strata'),
    ('Other cognition','IFS; mini-SEA; emotion recog (non-PD tables)','ctt; MDS-UPDRS 1.1','Absent','Extended with timing check','Distinct instruments; exclude if derived from outcome or collected after prediction index'),
    ('IDs, file and diagnosis fields','id, id EEG, path, diagnosis','participant_id, subject_id, group','participant_id, EEG, ID, GROUP, TYPE','Excluded','Linkage/cohort only; identifiers and group codes do not enter clinical features'),
    ('Follow-up fields','Unknown','longitudinal_clinical_data.tsv','Absent','Excluded','Post-index clinical information, including future MoCA')]
CORE = {'age':lambda p:number(p.get('_age')) is not None, 'sex':lambda p:p.get('_sex') in {'M','F'}}

def inventory(dataset, people, sources, targets):
    rows = []
    for source, raw, key, dictionary in sources:
        if not raw:
            continue
        grouped = defaultdict(list)
        for r in raw:
            if r.get(key):
                grouped[r[key]].append(r)
        for col in (k for k in raw[0] if not k.startswith('_')):
            description = dictionary.get(col,{})
            values = [r[col] for r in raw if present(r.get(col))]
            is_numeric = bool(values) and all(number(v) is not None for v in values)
            administrative = col.lower() in {'id','id eeg','id_eeg','participant_id','subject_id','subject','path','eeg','type','group','diagnosis','eeg_date','followup_date'}
            id_or_date = col.lower() in {'id','id eeg','id_eeg','participant_id','subject_id','subject','path','eeg','eeg_date','followup_date'}
            categorical = col.lower() in {'sex','gender','group','diagnosis','type','laterality','t1','rest','dwi','mf'}
            score = is_numeric and not administrative and not categorical
            levels = description.get('Levels') or ('Integer 0–30' if col.lower() in {'moca','moca_total'} else UNKNOWN)
            observed = ', '.join(f'{v}={n}' for v,n in sorted(Counter(values).items())) if categorical else UNKNOWN
            if 'moca' in col.lower():
                leakage = 'Outcome or potential outcome derivative'
            elif source.startswith('longitudinal'):
                leakage = 'Post-index follow-up'
            elif administrative:
                leakage = 'Administrative / excluded'
            elif col.lower().startswith(('ctt','ifs','mini','emotion')) or col=='1.1':
                leakage = 'Check contemporaneous availability and derivation'
            else:
                leakage = 'None identified'
            missing = {}
            for scope, universe in [('all',set(people)), ('source',set(grouped)),('moca_pd',targets)]:
                denom = len(universe)
                n = sum(any(present(r.get(col)) for r in grouped.get(s,[])) for s in universe)
                if universe is None or (scope=='moca_pd' and dataset=='BrainLat'):
                    denom = n = UNKNOWN
                missing.update({scope+'_n':denom,scope+'_nonmissing':n,
                                scope+'_missing':denom-n if denom!=UNKNOWN else UNKNOWN,
                                scope+'_missing_rate':round((denom-n)/denom,5) if denom not in (0,UNKNOWN) else UNKNOWN})
            # Only uniquely linked rows contribute clinical score summaries.
            unique = {i:a[0][col] for i,a in grouped.items() if len(a)==1 and present(a[0].get(col))}
            all_vals = [number(v) for v in unique.values() if number(v) is not None]
            pd_vals = [number(v) for i,v in unique.items() if i in targets and number(v) is not None]
            desc = description.get('Description') or ('MDS-UPDRS numbered item (release README); item anchors not supplied' if source.startswith('full_UPDRS') and col!='Subject' else UNKNOWN)
            if source.startswith('longitudinal') and col in ('eeg_date','followup_date'):
                desc = 'EEG index date' if col=='eeg_date' else 'Follow-up date'
            rows.append(dict(dataset=dataset,source=source,column=col,description=desc,
                             type='Identifier/date/path' if id_or_date else ('Categorical' if categorical else ('Numeric' if is_numeric else ('Unknown (no observed value)' if not values else 'Text/mixed'))),
                             units=description.get('Units') or ('years' if col=='years_education' else UNKNOWN),
                             documented_values=json.dumps(levels,ensure_ascii=False) if isinstance(levels,dict) else levels,
                             observed_categories=observed,
                             source_rows=len(raw),linked_subjects=len(grouped),
                             unlinked_rows=sum(not r.get(key) for r in raw),leakage=leakage,
                             **missing, **{f'all_{k}':v for k,v in stats(all_vals if score else []).items()},
                             **{f'moca_pd_{k}':v for k,v in stats(pd_vals if score else []).items()}))
    return rows

def longitudinal(sources, people):
    rows = next(a for name,a,_,_ in sources if name.startswith('longitudinal'))
    days = [(datetime.fromisoformat(r['followup_date'])-datetime.fromisoformat(r['eeg_date'])).days
            for r in rows if present(r.get('eeg_date')) and present(r.get('followup_date'))]
    return dict(dataset='PD-EEG',followup_rows=len(rows),matched_subjects=len({r['_key'] for r in rows if r['_key']}),
                valid_followup_moca=sum(moca(r['moca']) is not None for r in rows),
                paired_valid_moca=sum(moca(r['moca']) is not None and moca(people.get(r['_key'],{}).get('_moca')) is not None for r in rows),
                timing_note='Follow-up MoCA excluded; baseline assessment date not in participants.tsv',
                **{f'followup_minus_eeg_days_{k}':v for k,v in stats(days).items()})

def structure(dataset, root, people, recordings):
    counts = Counter(p.suffix or '(none)' for p in root.rglob('*') if p.is_file())
    record_ids = {r['subject_id'] for r in recordings}
    metadata_ids = {p.get('_eeg',i) for i,p in people.items() if not p.get('_inferred')}
    zip_path = root.with_suffix('.zip')
    zip_paths = []
    if zip_path.is_file():
        with ZipFile(zip_path) as z:
            zip_paths = z.namelist()
    sessions = defaultdict(set)
    per_subject = Counter()
    for r in recordings:
        per_subject[r['subject_id']]+=1
        sessions[r['subject_id']].add(r['session'])
    return dict(dataset=dataset, extensions=json.dumps(dict(sorted(counts.items()))),
        zip_pd_clinical_metadata_files=(sum(bool(re.search(r'(?:Cognition|Demographics|Records)_PD',n,re.I))
                                            for n in zip_paths) if dataset=='BrainLat' else 'N/A'),
        zip_fdt_files=sum(n.lower().endswith('.fdt') for n in zip_paths),
        participants_tsv=(root/'participants.tsv').is_file(),participants_json=(root/'participants.json').is_file(),
        phenotype_directory=(root/'phenotype').is_dir(),readme=next((p.name for p in root.glob('README*')),UNKNOWN),
        eeg_subject_ids=len(record_ids),clinical_subject_ids=len(metadata_ids),
        metadata_without_eeg=len(metadata_ids-record_ids),eeg_without_clinical_metadata=len(record_ids-metadata_ids),
        recordings_per_id=json.dumps(dict(sorted(Counter(per_subject.values()).items()))),
        session_labels_per_id=json.dumps(dict(sorted(Counter(len(v) for v in sessions.values()).items()))),
        unknown_session_recordings=sum(r['session']=='Unknown' for r in recordings))

def eligible(dataset, people, by_id):
    for key,p in people.items():
        r = by_id[p.get('_eeg',key)]
        raw = p.get('_moca')
        score = moca(raw)
        pd = p['_group']=='PD'
        rest = [q for q in r if q['task'] in ('rest','rest_HEP','reject_AR','reject_CH')]
        valid_rest = [q for q in rest if q['valid']]
        clinical = {name:test(p) for name,test in CORE.items()}
        exact23 = any(len(q['exact'])==len(TARGET) for q in valid_rest)
        all_features = all(clinical.values())
        yield dict(dataset=dataset,subject_id=key,group=p['_group'],source='EEG filename inferred' if p.get('_inferred') else 'Clinical metadata',
            moca_score=score,moca_status=UNKNOWN if p.get('_inferred') else ('valid' if score is not None else ('invalid' if present(raw) else 'missing')),
            age=number(p.get('_age')),sex=p.get('_sex'),recordings=len(r),rest_candidates=len(rest),
            valid_rest_recordings=len(valid_rest),valid_any_recordings=sum(q['valid'] for q in r),
            best_direct_channels=max((len(q['exact']) for q in valid_rest),default=0),
            exact23=exact23,clinical_age=UNKNOWN if p.get('_inferred') else clinical['age'],clinical_sex=UNKNOWN if p.get('_inferred') else clinical['sex'],clinical_age_sex=UNKNOWN if p.get('_inferred') else all_features,
            extended_clinical=((all_features and all(number(p.get(c)) is not None for c in ('disease_duration','ledd','updrs_part_iii'))) if dataset=='PD-EEG'
                               else (all_features and number(p.get('UPDRS')) is not None if dataset=='Iowa' else UNKNOWN)),
            moca_valid_eeg=pd and score is not None and bool(valid_rest),
            moca_exact23=pd and score is not None and exact23,
            moca_clinical_age_sex=UNKNOWN if p.get('_inferred') else pd and score is not None and all_features,
            multimodal_exact23=pd and score is not None and exact23 and all_features)

def channel_matrix(records, coordinates):
    out = []
    for channel in TARGET:
        row = {'channel':channel}
        for d in NAMES:
            rs = [r for r in records if r['dataset']==d and r['task'] in ('rest','reject_AR','reject_CH') and (d!='BrainLat' or r['group']=='PD')]
            exact = sum(channel in r['exact'] for r in rs)
            reference = sum(channel.lower()==r['reference_channel'] for r in rs)
            approx = {x['nearest_recorded_label'] for x in coordinates if x['dataset']==d and x['channel']==channel}
            if exact:
                status = f'Direct 10–20/10–10 label ({exact}/{len(rs)} headers)'
            elif reference:
                status = f'Reference; no independent stored channel ({reference}/{len(rs)} headers)'
            elif d=='BrainLat':
                status = 'Approximate coordinate candidates: '+', '.join(sorted(approx))+'; FDT absent'
            elif channel=='Cz' and d=='PD-EEG':
                status = 'Absent; VREF has no position; Cz acquisition reference Unverified'
            else:
                status = 'Absent; coordinate candidate: '+', '.join(sorted(approx)) if approx else 'Absent'
            row[d] = status
        out.append(row)
    return out


def compatibility_rows(subjects, records):
    targets = {(s['dataset'],s['subject_id']):s for s in subjects
               if s['group']=='PD' and s['moca_status']=='valid' and s['clinical_age_sex'] is True}
    rest = [r for r in records if r['task']=='rest' and r['valid'] and
            (r['dataset'],r['subject_id']) in targets]
    shared = set(TARGET).intersection(*(set(r['exact']) for r in rest)) if rest else set()
    result = []
    for name, required in [('Strict TARGET_23',set(TARGET)),('Observed intersection across eligible rest headers',shared)]:
        result.append(dict(policy=name,channels=len(required),labels=' '.join(c for c in TARGET if c in required),
                           **{d:len({r['subject_id'] for r in rest if r['dataset']==d and required and required<=set(r['exact'])}) for d in NAMES}))
    return result

def demographics_rows(subjects):
    rows=[]
    for d in NAMES:
        for label, subset in [('All PD', [s for s in subjects if s['dataset']==d and s['group']=='PD']),
                              ('PD with valid MoCA',[s for s in subjects if s['dataset']==d and s['group']=='PD' and s['moca_status']=='valid'])]:
            age=[s['age'] for s in subset if s['age'] is not None]
            sex=Counter(s['sex'] for s in subset)
            rows.append(dict(dataset=d,scope=label,n=len(subset) if d!='BrainLat' or label=='All PD' else UNKNOWN,
                             F=sex['F'] if d!='BrainLat' else UNKNOWN,M=sex['M'] if d!='BrainLat' else UNKNOWN,
                             sex_missing=len(subset)-sex['F']-sex['M'] if d!='BrainLat' else UNKNOWN,
                             age_observed=len(age) if d!='BrainLat' else UNKNOWN,
                             **{f'age_{k}':v for k,v in stats(age).items()}))
    return rows

def run():
    all_records = []
    all_subjects = []
    all_features = []
    structures = []
    summary = []
    moca_stats = []
    frequencies = []
    timing = []
    scenarios = []
    for d, folder in NAMES.items():
        path = ROOT/folder
        people, sources, duplicate = source_data(d,path)
        records = list(record_rows(d,path))
        by_id = defaultdict(list)
        for r in records:
            by_id[r['subject_id']].append(r)
            if d=='BrainLat' and r['group']=='PD':
                people.setdefault(r['subject_id'],{'_group':'PD','_inferred':True})
        structures.append(structure(d,path,people,records))
        all_records.extend(records)
        subjects = list(eligible(d,people,by_id))
        all_subjects.extend(subjects)
        pd = [s for s in subjects if s['group']=='PD']
        target = [s for s in pd if s['moca_status']=='valid']
        target_ids = {s['subject_id'] for s in target}
        clinical = inventory(d,people,sources,target_ids)
        all_features.extend(clinical)
        n_unknown = sum(s['moca_status']==UNKNOWN for s in pd)
        scores = [s['moca_score'] for s in target]
        distributions = Counter(scores)
        limits = stats(scores)
        outliers = sum(v < limits['q1']-1.5*limits['iqr'] or v > limits['q3']+1.5*limits['iqr'] for v in scores)
        missing = sum(s['moca_status']=='missing' for s in pd)
        invalid = sum(s['moca_status']=='invalid' for s in pd)
        groups = Counter(s['group'] for s in subjects)
        total_valid_rest = sum(bool(s['valid_rest_recordings']) for s in pd)
        summary.append(dict(dataset=d,total_subjects=len(subjects),counts_basis='Clinical IDs + inferred PD EEG IDs' if n_unknown else 'Clinical participant IDs',
                            PD=groups['PD'],HC=groups['HC'],AD=groups['AD'],FTD=groups['FTD'],MS=groups['MS'],
                            other=sum(n for g,n in groups.items() if g not in {'PD','HC','AD','FTD','MS'}),
                            set_recordings=len(records),structurally_valid_set_recordings=sum(r['valid'] for r in records),
                            pd_with_multiple_recordings=sum(s['recordings']>1 for s in pd), duplicate_clinical_or_link_ids=duplicate,
                            expected_pd_moca=EXPECTED[d],pd_moca_valid=UNKNOWN if n_unknown else len(target),
                            pd_moca_verified=len(target),pd_moca_unknown=n_unknown,
                            expected_delta=UNKNOWN if n_unknown else len(target)-EXPECTED[d],
                            pd_moca_and_valid_rest_eeg=sum(s['moca_valid_eeg'] for s in pd),
                            pd_valid_rest_eeg_all_moca_statuses=total_valid_rest,
                            pd_moca_and_exact23=sum(s['moca_exact23'] for s in pd),
                            pd_moca_and_age_sex=UNKNOWN if n_unknown else sum(s['moca_clinical_age_sex'] is True for s in pd),
                            pd_moca_and_exact23_and_age_sex=sum(s['multimodal_exact23'] for s in pd)))
        moca_stats.append(dict(dataset=d,pd=len(pd),valid=UNKNOWN if n_unknown else len(target),
                               missing=UNKNOWN if n_unknown else missing,missing_rate=UNKNOWN if n_unknown else round(missing/len(pd),5),
                               invalid=UNKNOWN if n_unknown else invalid,unknown=n_unknown,
                               below_26=UNKNOWN if n_unknown else sum(v<26 for v in scores),
                               at_least_26=UNKNOWN if n_unknown else sum(v>=26 for v in scores),
                               tukey_outliers=UNKNOWN if n_unknown else outliers,
                               below_pd_eeg_protocol_21=sum(v<21 for v in scores) if d=='PD-EEG' else 'N/A',**stats(scores)))
        for x in range(31):
            frequencies.append(dict(dataset=d,score=x,patients=UNKNOWN if n_unknown else distributions[x]))
        for name, criterion in (('Age',lambda s:s['clinical_age']),('Sex/Gender',lambda s:s['clinical_sex']),
                                ('Age + sex/gender',lambda s:s['clinical_age_sex']),('Age + sex/gender + cohort-specific motor/medication variables',lambda s:s['extended_clinical'] is True)):
            a = [s for s in target if criterion(s)]
            scenarios.append(dict(dataset=d,features=name,moca_and_clinical=UNKNOWN if n_unknown else len(a),
                                  and_valid_rest_eeg=sum(s['moca_valid_eeg'] for s in a),
                                  and_exact23=sum(s['moca_exact23'] for s in a),
                                  cohort_specific_fields={'PD-EEG':'Disease duration + LEDD + MDS-UPDRS III','Iowa':'Local UPDRS field; common scale Unverified','BrainLat':UNKNOWN}[d] if 'cohort-specific' in name else ''))
        if d=='PD-EEG':
            timing.append(longitudinal(sources,people))
        else:
            timing.append(dict(dataset=d,timing_note='Related studies report a single visit and within one hour of MoCA in rest preprint; individual interval and score correction Unverified' if d=='Iowa' else 'Local PD cognition metadata absent'))
    coordinates = coordinate_candidates(all_records)
    csv_out('dataset_summary',summary)
    csv_out('moca_statistics',moca_stats)
    csv_out('moca_score_counts',frequencies)
    verified_scores = [s['moca_score'] for s in all_subjects if s['group']=='PD' and s['moca_status']=='valid']
    csv_out('verified_pool_statistics',[dict(n=len(verified_scores),below_26=sum(v<26 for v in verified_scores),at_least_26=sum(v>=26 for v in verified_scores),**stats(verified_scores))])
    csv_out('pd_demographics',demographics_rows(all_subjects))
    csv_out('channel_policy_sensitivity',compatibility_rows(all_subjects,all_records))
    csv_out('structure_audit',structures)
    csv_out('moca_timing',timing)
    csv_out('channel_availability',channel_matrix(all_records,coordinates))
    csv_out('channel_coordinate_candidates',coordinates)
    csv_out('recording_conditions',recording_aggregates(all_records))
    csv_out('clinical_feature_inventory',all_features)
    csv_out('clinical_missing_rates',[{k:v for k,v in r.items() if k in ('dataset','source','column') or k.endswith(('_n','_missing','_missing_rate','_nonmissing'))} for r in all_features])
    csv_out('clinical_feature_availability',[dict(zip(('clinical_variable','BrainLat','PD-EEG','Iowa','class','harmonization_notes'),r)) for r in FEATURES])
    csv_out('clinical_eligibility_scenarios',scenarios)
    csv_out('subject_eligibility_private',all_subjects)
    csv_out('recording_audit_private',[{k:v for k,v in r.items() if k not in ('coords','side_coords')} for r in all_records])
    available = sum(s['moca_valid_eeg'] and s['clinical_age_sex'] is True for s in all_subjects)
    allocations=[]
    for pool,n in [('Strict TARGET_23 + age/sex',sum(s['multimodal_exact23'] for s in all_subjects)),
                   ('Conditional planning ceiling: valid rest + age/sex',available)]:
        for pct in (30,40,50):
            encoder = math.floor(n*pct/100+.5)
            fusion = n-encoder
            enc_val = math.floor(encoder*.2+.5)
            fusion_test = math.floor(fusion*.2+.5)
            fusion_val = math.floor(fusion*.15+.5)
            allocations.append(dict(pool=pool,eligible=n,encoder_percent=pct,fusion_percent=100-pct,
                                    encoder=encoder,encoder_train=encoder-enc_val,encoder_validation=enc_val,
                                    encoder_test='No independent test planned',fusion=fusion,
                                    fusion_train=fusion-fusion_test-fusion_val,fusion_validation=fusion_val,fusion_test=fusion_test,
                                    fusion_test_if_5fold_min=fusion//5,fusion_test_if_5fold_max=math.ceil(fusion/5)))
    csv_out('dataset_allocation_candidates',allocations)
    assert len(all_records)==sum(s['set_recordings'] for s in summary)
    assert sum(s['pd_moca_verified'] for s in summary)==sum(1 for s in all_subjects if s['group']=='PD' and s['moca_status']=='valid')
    return summary, moca_stats, all_subjects, all_features, allocations

if __name__ == '__main__':
    summary, moca_stats, _, _, _ = run()
    for row in summary:
        print(row)
