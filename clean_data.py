import pandas as pd, json
R='data/'
orders=pd.read_csv(R+'orders.csv')
cm={'bengaluru':'Bengaluru','bangalore':'Bengaluru','blr':'Bengaluru','mumbai':'Mumbai','bombay':'Mumbai',
    'gurugram':'Gurugram','gurgaon':'Gurugram','hyderabad':'Hyderabad','hyd':'Hyderabad'}
orders['city_clean']=orders['city'].str.strip().str.lower().map(cm)
assert orders.city_clean.notna().all()
ts=pd.to_datetime(orders['created_at'].str.replace('Z','',regex=False), format='ISO8601')
utc=orders['source_system']=='legacy_pos'
orders['created_ist']=ts.where(~utc, ts+pd.Timedelta(hours=5,minutes=30))
dedup=orders.drop_duplicates('order_id',keep='first').copy()
nt=dedup[~dedup.is_test]
delivered=nt[nt.status=='DELIVERED'].copy()
refunds=nt[nt.status=='REFUNDED'].copy()
refunds['base_id']=refunds.order_id.str.replace('-R','',regex=False)
print(len(orders),len(dedup),len(delivered),len(refunds))
launch=pd.Timestamp('2026-09-28')
stores=pd.read_csv(R+'stores.csv'); cost=json.load(open(R+'cost_sheet.json'))
rider=pd.read_csv(R+'cost_rider_by_hour.csv').set_index('hour')['rider_cost_per_order']
exp=pd.read_csv(R+'experiment_assignment.csv')
ref_map=refunds.groupby('base_id')['gmv'].sum()
full=delivered.copy()
full['hour']=full.created_ist.dt.hour
full['is_night']=full.hour<4
full['week']=((full.created_ist-pd.Timestamp('2026-08-03')).dt.days//7)+1
full['refund_amt']=full.order_id.map(ref_map).fillna(0)
full['net_gmv']=full.gmv+full.refund_amt
full=full.merge(exp[['customer_id','experiment_group']],on='customer_id',how='left')
full['net_rev']=cost['gross_margin_on_goods']*(full.gmv-full.discount)+full.delivery_fee
full['rider_cost']=full.hour.map(rider); full['pack_cost']=cost['packaging_cost_per_order']
full['margin_pre']=full.net_rev-full.rider_cost-full.pack_cost
full['on_time']=full.delivered_minutes<=full.promised_minutes
def band(h):
    if h<4:return '1. Night (0-4)'
    if h<6:return '2. Early morning (4-6)'
    if h<12:return '3. Morning (6-12)'
    if h<18:return '4. Afternoon (12-18)'
    if h<22:return '5. Evening (18-22)'
    return '6. Late evening (22-24)'
full['band']=full.hour.apply(band)
cols=['order_id','customer_id','store_id','city_clean','created_ist','week','hour','band','is_night','gmv','discount','delivery_fee','refund_amt','net_gmv','net_rev','rider_cost','pack_cost','margin_pre','on_time','experiment_group']
small=full[cols].copy(); small['since_launch']=small.created_ist>=launch
for c in ['gmv','discount','delivery_fee','refund_amt','net_gmv','net_rev','margin_pre']: small[c]=small[c].round(2)
small.to_parquet('orders_clean_rebuilt.parquet',index=False)
print('rows',len(small),'since launch',small.since_launch.sum(),'night SL',(small.is_night&small.since_launch).sum())
print('night orders pre-launch:',(small.is_night&~small.since_launch).sum())
print('exp group NaN:',small.experiment_group.isna().sum())
print('night orders at non-enabled stores:',small[small.is_night].merge(stores,on='store_id').pipe(lambda x:(~x.night_enabled).sum()))
print('last date',small.created_ist.max())
