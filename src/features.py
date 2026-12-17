"""Independent reconstruction for the 5th ETRI Human Understanding AI Paper Challenge.
DACON / ETRI https://dacon.io/competitions/official/236690/data
See README for references, input restrictions and validation limits.
"""
from pathlib import Path

import numpy as np
import pandas as pd

USER = "subject_id"
DAY = "lifelog_date"
SLEEP = "sleep_date"
KEY = [USER, SLEEP, DAY]
TARGETS = "Q1 Q2 Q3 S1 S2 S3 S4".split()
WINDOWS = """pedo_total_steps pedo_total_calories pedo_total_distance
screen_on_ratio screen_night_on screen_eve_ratio act_active_ratio act_still_ratio
mlight_all_mean wlight_all_mean gps_moving_ratio usage_late_ratio usage_eve_ratio
ac_presleep_charging""".split()


def mean(a):
    return np.nanmean(a) if len(a) else np.nan


def describe(prefix, a):
    names = "mean std min max median q25 q75".split()
    values = ([mean(a), np.nanstd(a), np.nanmin(a), np.nanmax(a), np.nanmedian(a),
               *np.nanpercentile(a, [25, 75])] if len(a) else [np.nan] * 7)
    return {prefix + "_" + k: value for k, value in zip(names, values)}


def activity(g, hour):
    a = g.m_activity.to_numpy()
    result = {f"act_{i}_ratio": mean(a == i) for i in (0, 3, 4, 7, 8)}
    result.update(act_active_ratio=mean(np.isin(a, [3, 7, 8])),
                  act_still_ratio=mean(a == 0), act_n_records=len(a))
    for key, start, stop in [('morn', 6, 12), ('aftn', 12, 18), ('eve', 18, 22), ('night', 22, 30)]:
        subset = a[(hour - start) % 24 < stop - start]
        result[f'act_{key}_active'] = mean(np.isin(subset, [7, 8]))
        result[f'act_{key}_still'] = mean(subset == 0)
    result['act_presleep_active'] = mean(np.isin(a[hour >= 22], [7, 8]))
    return result


def steps(g, hour):
    n = g.step.sum()
    return dict(pedo_total_steps=n, pedo_total_distance=g.distance.sum(),
                pedo_total_calories=g.burned_calories.sum(), pedo_max_speed=g.speed.max(),
                pedo_mean_speed=g.speed.mean(), pedo_running_steps=g.running_step.sum(),
                pedo_walking_steps=g.walking_step.sum(), pedo_run_ratio=g.running_step.sum()/(n+1),
                pedo_evening_steps=g.step[(hour >= 18) & (hour < 22)].sum(),
                pedo_step_freq_mean=g.step_frequency.mean(), pedo_step_freq_max=g.step_frequency.max(),
                pedo_active_hours=(g.step.groupby(hour).sum() > 50).sum())


def screen(g, hour):
    a = g.m_screen_use.to_numpy()
    result = dict(screen_on_total=sum(a > 0), screen_on_ratio=mean(a > 0),
                  screen_unlock_cnt=sum(a[1:] > a[:-1]))
    for name, keep in [('night', (hour >= 22) | (hour < 2)), ('eve', hour >= 20),
                       ('presleep', hour >= 22)]:
        result[f'screen_{name}_on'] = sum(a[keep] > 0)
        result[f'screen_{name}_ratio'] = mean(a[keep] > 0)
    return result


def light(g, hour, sensor):
    series = g[sensor + "_light"]
    a = series.dropna().to_numpy()
    prefix = sensor + 'light_'
    result = describe(prefix + 'all', a)
    for key, left in [('eve', 18), ('morn', 6), ('night', 22)]:
        result[prefix + key + '_mean'] = mean(series[(hour >= left) & (hour < left+4)].dropna().values)
    result[prefix+'dark_ratio'] = mean(a < 10)
    result[prefix+'bright_ratio'] = mean(a > 1000)
    return result


def charge(g, hour):
    c = g.m_charging.to_numpy()
    return dict(ac_charging_ratio=c.mean(), ac_eve_charging=mean(c[hour >= 21]),
                ac_night_charging=mean(c[(hour >= 22) | (hour < 4)]),
                ac_presleep_charging=mean(c[hour >= 22]))


def nested(g, hour, name, decode):
    # The historical list-only check skipped Arrow's ndarray cells.
    cells = g[name]
    accepted = (list, np.ndarray) if decode else (list,)
    entries = [(h, item) for h, seq in zip(hour, cells) if isinstance(seq, accepted)
               for item in seq if isinstance(item, dict)]
    if name == 'm_gps':
        speed, lat, lon = [np.array([point.get(k, 0) for _, point in entries])
                           for k in ('speed', 'latitude', 'longitude')]
        return dict(gps_mean_speed=mean(speed), gps_max_speed=np.nanmax(speed) if entries else np.nan,
                    gps_moving_ratio=mean(speed > 0.5), gps_lat_std=np.nanstd(lat) if entries else np.nan,
                    gps_lon_std=np.nanstd(lon) if entries else np.nan,
                    gps_total_disp=np.sqrt(np.diff(lat)**2 + np.diff(lon)**2).sum())
    if name == 'm_usage_stats':
        amounts = [(h, app.get('total_time', 0) or 0) for h, app in entries]
        total = sum(t for _, t in amounts)
        late = sum(t for h, t in amounts if h >= 22 or h < 2)
        evening = sum(t for h, t in amounts if h >= 18)
        return dict(usage_total_time=total, usage_n_apps=len(entries), usage_late_time=late,
                    usage_late_ratio=late/(1+total), usage_eve_time=evening, usage_eve_ratio=evening/(1+total))
    if name == 'm_wifi':
        signal = [net.get('rssi', -100) for _, net in entries]
        return dict(wifi_n_unique=len({net.get('bssid', '') for _, net in entries}),
                    wifi_mean_rssi=mean(signal), wifi_max_rssi=max(signal, default=np.nan))
    if name == 'm_ble':
        return dict(ble_n_unique=len({item.get('address', '') for _, item in entries}), ble_n_scans=len(g))
    mappings = [{pair[0]: float(pair[1]) for pair in seq if isinstance(pair, accepted) and len(pair)==2}
                for seq in cells if isinstance(seq, accepted)]
    return {**{'amb_'+k.lower()+'_mean': mean([m.get(k, 0) for m in mappings])
               for k in ['Music', 'Speech', 'Silence']}, 'amb_n_records': len(g)}


def morning(sensor, g):
    h = g.timestamp.dt.hour
    early = g[h < 9]
    if sensor == 'wHr':
        if early.empty:
            return {}
        buckets = [[] for _ in range(9)]
        records = []
        for stamp, cell in zip(early.timestamp, early.heart_rate):
            a = np.asarray(cell, dtype=float).ravel()
            valid = a[a > 0].tolist()
            buckets[stamp.hour].extend(valid)
            records.extend(valid)
        a = np.asarray(records)
        out = describe('slp_hr', a)
        out.update(slp_hr_deep_ratio=mean(a < 55), slp_hr_awake_ratio=mean(a > 75),
                   slp_hr_light_ratio=mean((a >= 55) & (a <= 75)),
                   slp_hr_rmssd=np.sqrt(mean(np.diff(a)**2)) if len(a)>1 else np.nan,
                   slp_hr_n_records=len(early))
        for key, start in [('early', 0), ('late', 6), ('mid', 3)]:
            out[f'slp_hr_{key}_mean'] = mean(sum(buckets[start:start+3], []))
        out['slp_hr_range'] = np.ptp(a) if len(a) else np.nan
        roll = pd.Series(a).rolling(5, min_periods=1).mean()
        out['slp_hr_spike_count'] = (abs(a-roll)>15).sum() if len(a)>5 else np.nan
        return out
    if sensor == 'wPedo':
        return dict(slp_pedo_steps=early.step.sum(), slp_pedo_active=(early.step > 5).sum(),
                    slp_pedo_calories=early.burned_calories.sum(), slp_pedo_n_records=len(early),
                    slp_pedo_mid_steps=g.step[h.between(2, 4)].sum())
    if sensor == 'mActivity':
        a = early.m_activity.values
        return dict(slp_act_still_ratio=mean(a == 0), slp_act_active_ratio=mean(np.isin(a, [7,8])),
                    slp_act_n_records=len(a))
    if sensor == 'mScreenStatus':
        on = early.m_screen_use.values > 0
        return dict(slp_screen_on=sum(on) if len(on) else np.nan, slp_screen_ratio=mean(on))
    a = early.w_light.dropna().values
    return dict(slp_wlight_mean=mean(a), slp_wlight_dark=mean(a < 5), slp_wlight_light=mean(a > 100))


def aggregate(folder, decode):
    daily, sleep = [], {}
    simple = {'mActivity': activity, 'wPedo': steps, 'mScreenStatus': screen,
              'mLight': lambda g,h: light(g,h,'m'), 'wLight': lambda g,h: light(g,h,'w'),
              'mACStatus': charge}
    multi = dict(mGps='m_gps', mUsageStats='m_usage_stats', mWifi='m_wifi',
                 mBle='m_ble', mAmbience='m_ambience')
    for sensor in [*simple, *multi, 'wHr']:
        frame = pd.read_parquet(folder / f'ch2025_{sensor}.parquet')
        frame['timestamp'] = pd.to_datetime(frame.timestamp)
        rows, nights = [], []
        for (person, day), g in frame.groupby([USER, frame.timestamp.dt.normalize()]):
            hour = g.timestamp.dt.hour.to_numpy()
            if sensor != 'wHr':
                features = (simple[sensor](g,hour) if sensor in simple else
                            nested(g, hour, multi[sensor], decode))
                rows.append({USER: person, DAY: day, **features})
            if sensor in ('wHr','wPedo','mActivity','mScreenStatus','wLight'):
                values = morning(sensor,g)
                if values:
                    nights.append({USER: person, SLEEP: day, **values})
        if rows:
            daily.append(pd.DataFrame(rows).set_index([USER, DAY]))
        if nights:
            sleep[sensor] = pd.DataFrame(nights).set_index([USER, SLEEP])
    order = ['wHr','wPedo','mActivity','mScreenStatus','wLight']
    return (pd.concat(daily,axis=1).sort_index().reset_index(),
            pd.concat([sleep[k] for k in order],axis=1).reset_index())


def build(root: Path, decode=False):
    train, sample = [pd.read_csv(root / ('ch2026_'+k+'.csv'), parse_dates=[DAY,SLEEP])
                     for k in ['metrics_train','submission_sample']]
    daily, sleep = aggregate(root/'ch2025_data_items', decode)
    raw = list(daily.columns[2:])
    keys = pd.concat([train[KEY],sample[KEY]],ignore_index=True)
    daily = daily.merge(keys[[USER,DAY]].drop_duplicates(), how='outer', on=[USER,DAY])
    daily = daily.sort_values([USER,DAY]).reset_index(drop=True)
    dates = daily[DAY].dt
    daily = daily.assign(dow=dates.weekday, month=dates.month, week=dates.isocalendar().week.astype(int),
                         is_weekend=(dates.weekday>=5).astype(int),
                         subject_num=daily[USER].str.extract(r'(\d+)',expand=False).astype(int))
    history = {}
    for col in WINDOWS:
        group = daily.groupby(USER)[col]
        history[col+'_lag1'] = group.shift()
        history[col+'_lag2'] = group.shift(2)
        for w in (3,7,14):
            history[f'{col}_roll{w}'] = group.transform(lambda s: s.shift().rolling(w,min_periods=1).mean())
    daily = pd.concat([daily,pd.DataFrame(history)],axis=1)
    return train, keys, daily, sleep, raw


def inputs(parts, fit=None):
    """Use fit indices for fold-local labels and scaling. None reproduces historical leakage."""
    train, keys, daily, sleep, raw = parts
    fit_rows = train.index if fit is None else fit
    reference = daily if fit is None else daily.merge(train.loc[fit_rows,[USER,DAY]],on=[USER,DAY])
    stats = reference.groupby(USER)[raw]
    def align(table):
        return table.reindex(daily[USER]).set_axis(daily.index)
    z = (daily[raw]-align(stats.mean())) / align(stats.std()).replace(0,np.nan)
    enriched = pd.concat([daily,z.add_suffix('_subj_z')],axis=1)
    base = keys.merge(enriched,on=[USER,DAY],how='left',validate='many_to_one')
    base = base.merge(sleep,on=[USER,SLEEP],how='left',validate='many_to_one')
    frame = keys.join(train.loc[fit_rows,TARGETS]).sort_values([USER,DAY])
    past = frame.groupby(USER)[TARGETS].shift()
    means = {w: past.groupby(frame[USER]).rolling(w,min_periods=1).mean().droplevel(0)
             for w in (3,7,14,21)}
    columns = {}
    for t in TARGETS:
        for w, values in means.items():
            columns[f'{t}_enc{w}'] = values[t]
        columns[t+'_lag1'] = past[t]
    X = pd.concat([base.drop(columns=KEY),pd.DataFrame(columns)],axis=1)
    return X.replace([np.inf,-np.inf],np.nan)
