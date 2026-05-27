import pandas as pd
from sklearn.model_selection import train_test_split

def resplit_train_valid(excel_path, train_ratio=0.8, random_seed=3407):
    """
    Split the dataset dynamically into Train and Valid subsets while keeping 
    Test1 and Test2 splits untouched.
    """
    print(f"[*] Reading Excel file: {excel_path}")
    df = pd.read_excel(excel_path)
    
    if 'Split' not in df.columns:
        print("[-] Error: 'Split' column not found in Excel.")
        return
        
    mask = df['Split'].isin(['Train', 'Valid'])
    df_train_val = df[mask].copy()
    
    total_count = len(df_train_val)
    print(f"[*] Found {total_count} internal samples for split adjustment.")
    
    if total_count == 0:
        print("[-] No Train/Valid samples found, skipping split adjustment.")
        return
        
    if '新标签' in df.columns:
        labels = df_train_val['新标签']
    elif '类别' in df.columns:
        labels = df_train_val['类别']
    else:
        labels = None

    idx_train, idx_valid = train_test_split(
        df_train_val.index, 
        train_size=train_ratio, 
        random_state=random_seed, 
        stratify=labels
    )
    
    df.loc[idx_train, 'Split'] = 'Train'
    df.loc[idx_valid, 'Split'] = 'Valid'
    
    print(f"[*] Resplit completed! Ratio: Train={train_ratio*100:.0f}% | Valid={(1-train_ratio)*100:.0f}%")
    print(f"    - Train: {len(idx_train)} cases")
    print(f"    - Valid: {len(idx_valid)} cases")
    
    output_path = excel_path.replace(".xlsx", f"_resplit.xlsx")
    df.to_excel(output_path, index=False)
    print(f"\n[Done] Split updated file saved to:\n  👉 {output_path}")

if __name__ == "__main__":
    path = r"D:\Data\Jmszxyy\骨松四分类\Dataset\All\All.xlsx"
    resplit_train_valid(path, train_ratio=0.8, random_seed=42)

