# 🔧 Troubleshooting Guide - Smart Sales Analytics Dashboard

## 📋 Quick Reference

### 🚨 Emergency Fixes
- **Cluster Issues**: [Jump to Cluster Problems](#cluster-problems)
- **Code Errors**: [Jump to Code Execution Issues](#code-execution-issues)
- **Visualization Problems**: [Jump to Visualization Issues](#visualization-issues)
- **Memory Errors**: [Jump to Memory Issues](#memory-issues)
- **Cost Concerns**: [Jump to Cost Management](#cost-management)

---

## 🖥️ Cluster Problems

### Problem: Cluster Won't Start
**Symptoms**: Cluster stuck in "Pending" or "Starting" state

**Solutions**:
1. **Check Azure Credits**:
   ```
   Azure Portal → Subscriptions → Your Subscription → Overview
   Verify you have remaining credits/budget
   ```

2. **Try Different Region**:
   - East US, West US 2, or Central US usually have good availability
   - Recreate cluster in different region if needed

3. **Change Node Type**:
   ```
   Instead of: Standard_DS3_v2
   Try: Standard_DS4_v2 or Standard_D4s_v3
   ```

4. **Reduce Cluster Size**:
   - Ensure "Single Node" is selected
   - Don't use multi-node for learning

### Problem: Cluster Terminates Unexpectedly
**Symptoms**: Cluster shuts down during work

**Solutions**:
1. **Increase Auto-termination**:
   ```
   Cluster Settings → Advanced → Auto Termination
   Set to: 240 minutes (4 hours)
   ```

2. **Check Activity**:
   - Cluster terminates after inactivity period
   - Run a simple command to keep it active

3. **Monitor Costs**:
   - Azure may terminate if approaching spending limits
   - Check Azure Cost Management

### Problem: Can't Connect Notebook to Cluster
**Symptoms**: "Detached" status, can't select cluster

**Solutions**:
1. **Refresh Browser**: Press F5 or Ctrl+R
2. **Restart Cluster**: 
   ```
   Compute → Your Cluster → Restart
   Wait 3-5 minutes
   ```
3. **Check Permissions**:
   - Ensure you're the cluster owner
   - Verify workspace access permissions

---

## 💻 Code Execution Issues

### Problem: Import Errors
**Symptoms**: `ModuleNotFoundError` or `ImportError`

**Solutions**:
1. **Use ML Runtime**:
   ```
   Cluster Configuration → Runtime Version
   Select: 13.3 LTS ML (includes ML libraries)
   ```

2. **Install Missing Packages**:
   ```python
   %pip install plotly pandas numpy scikit-learn
   dbutils.library.restartPython()
   ```

3. **Restart Python Kernel**:
   ```python
   # Run this in a cell
   dbutils.library.restartPython()
   ```

### Problem: Data Not Found Errors
**Symptoms**: `Table not found` or `File not found`

**Solutions**:
1. **Run Notebooks in Order**:
   - Always start with Notebook 1 (Data Setup)
   - Don't skip notebooks

2. **Check Database Creation**:
   ```sql
   %sql
   SHOW DATABASES;
   SHOW TABLES IN sales_analytics;
   ```

3. **Recreate Data**:
   - Re-run Notebook 1 completely
   - Ensure all cells execute successfully

### Problem: Syntax Errors
**Symptoms**: `SyntaxError` or `IndentationError`

**Solutions**:
1. **Copy Code Exactly**: Don't modify provided code
2. **Check Cell Type**: Ensure Python cells use Python, SQL cells use SQL
3. **Restart and Clear**:
   ```
   Kernel → Restart & Clear Output
   Re-run from beginning
   ```

### Problem: Long Running Cells
**Symptoms**: Cell runs for very long time

**Solutions**:
1. **Check Cluster Resources**:
   ```
   Cluster → Metrics → CPU/Memory usage
   If high, restart cluster
   ```

2. **Reduce Data Size**:
   ```python
   # In data generation, reduce records
   sales_df = generate_sales_data(5000)  # Instead of 10000
   ```

3. **Interrupt and Restart**:
   - Click "Cancel" on running cell
   - Restart cluster if needed

---

## 📊 Visualization Issues

### Problem: Charts Not Displaying
**Symptoms**: Empty space where charts should be

**Solutions**:
1. **Enable JavaScript**: Ensure browser JavaScript is enabled
2. **Try Different Browser**: Chrome or Firefox work best
3. **Clear Browser Cache**: 
   ```
   Ctrl+Shift+Delete (Windows)
   Cmd+Shift+Delete (Mac)
   ```

4. **Reinstall Plotly**:
   ```python
   %pip install --upgrade plotly
   dbutils.library.restartPython()
   ```

### Problem: Interactive Features Not Working
**Symptoms**: Can't hover, zoom, or interact with charts

**Solutions**:
1. **Check Plotly Version**:
   ```python
   import plotly
   print(plotly.__version__)  # Should be 5.10+
   ```

2. **Use Databricks Display**:
   ```python
   # Instead of fig.show()
   displayHTML(fig.to_html())
   ```

3. **Simplify Visualizations**:
   - Reduce data points if too many
   - Use simpler chart types

### Problem: Charts Look Different
**Symptoms**: Colors, fonts, or layout different from expected

**Solutions**:
1. **Set Plotly Template**:
   ```python
   import plotly.io as pio
   pio.templates.default = "plotly_white"
   ```

2. **Update Display Settings**:
   ```python
   # Ensure consistent sizing
   fig.update_layout(width=800, height=600)
   ```

---

## 🧠 Memory Issues

### Problem: Out of Memory Errors
**Symptoms**: `OutOfMemoryError` or cluster crashes

**Solutions**:
1. **Restart Cluster**: 
   ```
   Compute → Restart
   Wait for green status
   ```

2. **Upgrade Node Type**:
   ```
   From: Standard_DS3_v2 (14 GB)
   To: Standard_DS4_v2 (28 GB)
   ```

3. **Reduce Data Size**:
   ```python
   # Generate smaller dataset
   sales_df = generate_sales_data(5000)  # Reduce from 10000
   ```

4. **Clear Variables**:
   ```python
   # At end of notebooks
   del large_dataframes
   import gc
   gc.collect()
   ```

### Problem: Slow Performance
**Symptoms**: Code runs very slowly

**Solutions**:
1. **Check Cluster Utilization**:
   ```
   Cluster → Metrics
   Look for high CPU/Memory usage
   ```

2. **Optimize Code**:
   ```python
   # Use vectorized operations
   df['new_col'] = df['col1'] * df['col2']  # Good
   # Avoid loops when possible
   ```

3. **Use Spark When Needed**:
   ```python
   # For large datasets, use Spark
   spark_df = spark.createDataFrame(pandas_df)
   ```

---

## 💰 Cost Management

### Problem: Unexpected Costs
**Symptoms**: Higher than expected Azure charges

**Solutions**:
1. **Check Running Resources**:
   ```
   Azure Portal → All Resources
   Look for running Databricks clusters
   ```

2. **Set Up Alerts**:
   ```
   Azure Portal → Cost Management → Budgets
   Create budget alert at $50
   ```

3. **Auto-terminate Clusters**:
   ```
   Cluster Settings → Auto Termination: 60 minutes
   ```

4. **Use Spot Instances** (Advanced):
   ```
   Cluster Settings → Advanced → Spot Instances
   Can reduce costs by 60-80%
   ```

### Problem: Free Credits Exhausted
**Symptoms**: Services stop working, billing notifications

**Solutions**:
1. **Check Credit Balance**:
   ```
   Azure Portal → Subscriptions → Overview
   View remaining credits
   ```

2. **Optimize Usage**:
   - Use smaller clusters
   - Terminate when not in use
   - Delete unused resources

3. **Upgrade to Pay-as-you-go**: If you want to continue learning

---

## 🔍 Debugging Techniques

### General Debugging Steps:

1. **Read Error Messages Carefully**:
   - Look for specific line numbers
   - Identify the actual error (not just the last line)

2. **Check Prerequisites**:
   - Ensure previous notebooks ran successfully
   - Verify data exists before using it

3. **Test in Small Steps**:
   ```python
   # Instead of running large blocks
   print("Step 1 complete")
   # ... some code ...
   print("Step 2 complete")
   ```

4. **Use Print Statements**:
   ```python
   print(f"DataFrame shape: {df.shape}")
   print(f"Columns: {df.columns.tolist()}")
   print(f"Data types: {df.dtypes}")
   ```

5. **Check Data Quality**:
   ```python
   # Always verify your data
   print(df.head())
   print(df.info())
   print(df.describe())
   ```

---

## 📞 Getting Additional Help

### Databricks Community:
- **Forum**: [community.databricks.com](https://community.databricks.com)
- **Documentation**: [docs.databricks.com](https://docs.databricks.com)
- **Training**: [academy.databricks.com](https://academy.databricks.com)

### Azure Support:
- **Portal**: Azure Portal → Help + Support
- **Documentation**: [docs.microsoft.com/azure](https://docs.microsoft.com/azure)
- **Community**: [Microsoft Q&A](https://docs.microsoft.com/answers/)

### Stack Overflow:
- Tag questions with: `databricks`, `azure`, `pyspark`
- Include error messages and code snippets
- Describe what you were trying to accomplish

### Best Practices for Getting Help:

1. **Include Error Messages**: Copy the full error, not just description
2. **Provide Context**: What were you trying to do?
3. **Share Code**: Include the problematic code (remove sensitive data)
4. **Describe Environment**: Mention cluster type, runtime version
5. **Show What You Tried**: List troubleshooting steps already attempted

---

## ✅ Prevention Checklist

To avoid common issues:

- [ ] **Use ML Runtime** (13.3 LTS ML)
- [ ] **Single Node Cluster** for learning
- [ ] **Auto-termination enabled** (120 minutes)
- [ ] **Run notebooks in order** (1 → 2 → 3 → 4)
- [ ] **Don't modify provided code** unless instructed
- [ ] **Monitor Azure costs** regularly
- [ ] **Save work frequently** (notebooks auto-save)
- [ ] **Restart cluster** if performance degrades

---

## 🎯 Success Tips

1. **Be Patient**: AI model training takes time
2. **Read Explanations**: Understand what each cell does
3. **Experiment Safely**: Make copies before modifying code
4. **Learn Gradually**: Don't rush through notebooks
5. **Ask Questions**: Use community resources when stuck

**Remember**: Every expert was once a beginner. You're doing great! 🌟

---

## 📝 Quick Command Reference

### Useful Databricks Commands:
```python
# Restart Python kernel
dbutils.library.restartPython()

# Check available data
%sql SHOW TABLES

# Display DataFrame info
display(df.head())
df.info()

# Clear cell outputs
# Kernel → Restart & Clear Output

# Install packages
%pip install package_name

# Check cluster status
# Compute → Your Cluster → View Details
```

### Useful SQL Commands:
```sql
-- Check databases
SHOW DATABASES;

-- Check tables
SHOW TABLES IN database_name;

-- Quick data check
SELECT * FROM table_name LIMIT 10;

-- Table info
DESCRIBE table_name;
```

**Happy troubleshooting!** 🔧✨
