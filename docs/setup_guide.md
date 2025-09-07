# 🚀 Complete Setup Guide - Smart Sales Analytics Dashboard

## 📋 Table of Contents
1. [Prerequisites](#prerequisites)
2. [Azure Account Setup](#azure-account-setup)
3. [Databricks Workspace Creation](#databricks-workspace-creation)
4. [Cluster Configuration](#cluster-configuration)
5. [Project Import](#project-import)
6. [Running the Notebooks](#running-the-notebooks)
7. [Troubleshooting](#troubleshooting)

## 🎯 Prerequisites

### What You Need:
- **Computer**: Windows, Mac, or Linux with internet connection
- **Web Browser**: Chrome, Firefox, Safari, or Edge (latest version)
- **Email Address**: For Azure account registration
- **Time**: 2-3 hours for complete setup and execution

### What You DON'T Need:
- ❌ Programming experience (we provide all code!)
- ❌ Local software installation
- ❌ Expensive hardware
- ❌ Previous AI/ML knowledge

## 🌟 Azure Account Setup

### Step 1: Create Free Azure Account

1. **Go to Azure Portal**: Visit [portal.azure.com](https://portal.azure.com)
2. **Click "Create Account"** or "Start Free"
3. **Provide Information**:
   - Email address
   - Phone number (for verification)
   - Credit card (for identity verification - won't be charged for free tier)
4. **Verify Account**: Follow email and SMS verification steps
5. **Complete Setup**: Accept terms and conditions

### 💰 Free Tier Benefits:
- **$200 credit** for first 30 days
- **12 months** of free services
- **Always free** services (sufficient for this project)

### 💡 Cost Estimation:
- **This project cost**: $5-15 total (well within free credit)
- **Databricks cluster**: ~$2-5 per hour when running
- **Storage**: Minimal cost (pennies)

## 🏗️ Databricks Workspace Creation

### Step 2: Create Databricks Service

1. **In Azure Portal**: Click "Create a resource"
2. **Search**: Type "Azure Databricks" and select it
3. **Click "Create"**

### Step 3: Configure Workspace

Fill in the following details:

#### **Basics Tab:**
- **Subscription**: Select your Azure subscription
- **Resource Group**: 
  - Create new: `databricks-ai-project`
- **Workspace Name**: `my-ai-dashboard`
- **Region**: Choose closest to your location:
  - US: East US, West US 2, Central US
  - Europe: West Europe, North Europe
  - Asia: Southeast Asia, East Asia
- **Pricing Tier**: **Standard** (sufficient for this project)

#### **Networking Tab:**
- Leave default settings (public network access)

#### **Advanced Tab:**
- Leave default settings

#### **Tags Tab:**
- Optional: Add tags for organization
  - `Project: AI-Dashboard`
  - `Environment: Learning`

### Step 4: Deploy Workspace

1. **Click "Review + Create"**
2. **Verify settings** and click "Create"
3. **Wait for deployment** (5-10 minutes)
4. **Click "Go to resource"** when complete

## ⚙️ Cluster Configuration

### Step 5: Launch Databricks Workspace

1. **In Azure Portal**: Go to your Databricks resource
2. **Click "Launch Workspace"**
3. **Sign in** with your Azure credentials
4. **Accept permissions** if prompted

### Step 6: Create Compute Cluster

1. **Click "Compute"** in left sidebar
2. **Click "Create Compute"**
3. **Configure cluster**:

#### **Cluster Configuration:**
```
Cluster Name: ai-dashboard-cluster
Cluster Mode: Single Node
Access Mode: Single User
Databricks Runtime: 13.3 LTS ML (includes ML libraries)
Node Type: Standard_DS3_v2 (14 GB Memory, 4 Cores)
```

#### **Advanced Options:**
- **Auto Termination**: 120 minutes (saves costs)
- **Worker Type**: Same as driver (Single Node)
- **Enable Autoscaling**: No (Single Node)

4. **Click "Create Compute"**
5. **Wait for cluster start** (3-5 minutes)

### 💡 Cluster Tips:
- **Start cluster** only when working on project
- **Terminate cluster** when done to save costs
- **Use Single Node** for learning (cheaper than multi-node)

## 📁 Project Import

### Step 7: Import Project Notebooks

#### Option A: Import Individual Notebooks

1. **Download notebooks** from this repository
2. **In Databricks**: Click "Workspace" → "Users" → Your email
3. **Right-click** → "Import"
4. **Upload each notebook**:
   - `01_data_setup.py`
   - `02_ai_models.py`
   - `03_dashboard.py`
   - `04_insights.py`

#### Option B: Import as Archive (if available)

1. **Create .dbc archive** from all notebooks
2. **Import archive** to Databricks workspace
3. **Extract to folder**: `/Users/your-email/ai-dashboard/`

### Step 8: Attach Notebooks to Cluster

1. **Open each notebook**
2. **Click "Connect"** dropdown at top
3. **Select your cluster**: `ai-dashboard-cluster`
4. **Wait for connection** (green dot appears)

## 🚀 Running the Notebooks

### Step 9: Execute Notebooks in Order

#### **Notebook 1: Data Setup** (30 minutes)
- **Purpose**: Generate sample data and explore patterns
- **What it does**:
  - Creates 10,000 realistic sales transactions
  - Builds beautiful visualizations
  - Prepares data for AI models
- **Run**: Execute all cells from top to bottom
- **Expected output**: Charts, statistics, and saved data

#### **Notebook 2: AI Models** (45 minutes)
- **Purpose**: Build machine learning models
- **What it does**:
  - Trains sales prediction model
  - Creates customer segmentation
  - Builds forecasting model
  - Detects anomalies
- **Run**: Execute all cells sequentially
- **Expected output**: Model performance metrics and predictions

#### **Notebook 3: Dashboard** (30 minutes)
- **Purpose**: Create interactive dashboard
- **What it does**:
  - Builds executive summary dashboard
  - Creates customer analytics
  - Shows AI insights visually
  - Generates real-time metrics
- **Run**: Execute all cells for visualizations
- **Expected output**: Beautiful interactive charts

#### **Notebook 4: Insights** (30 minutes)
- **Purpose**: Generate AI-powered business insights
- **What it does**:
  - Discovers hidden patterns automatically
  - Creates predictive forecasts
  - Generates executive reports
  - Provides actionable recommendations
- **Run**: Execute all cells for complete analysis
- **Expected output**: Business insights and recommendations

### 📊 Expected Results:

After running all notebooks, you'll have:
- ✅ **10,000 sample transactions** analyzed
- ✅ **4 AI models** trained and ready
- ✅ **15+ interactive visualizations** created
- ✅ **Business insights** automatically generated
- ✅ **Executive reports** ready for presentation

## 🔧 Troubleshooting

### Common Issues and Solutions:

#### **Issue: Cluster won't start**
```
Solution:
1. Check Azure subscription is active
2. Verify region has capacity
3. Try different node type (Standard_DS4_v2)
4. Contact Azure support if persistent
```

#### **Issue: Notebook won't attach to cluster**
```
Solution:
1. Ensure cluster is running (green status)
2. Refresh browser page
3. Restart cluster if needed
4. Check cluster permissions
```

#### **Issue: Code execution errors**
```
Solution:
1. Run cells in order (don't skip)
2. Wait for each cell to complete
3. Restart cluster if memory issues
4. Check for typos in any manual edits
```

#### **Issue: Visualizations not displaying**
```
Solution:
1. Ensure all libraries are installed
2. Restart Python kernel
3. Re-run import cells
4. Check browser JavaScript is enabled
```

#### **Issue: Out of memory errors**
```
Solution:
1. Restart cluster
2. Reduce data size in notebooks
3. Upgrade to larger node type
4. Use Standard_DS4_v2 instead of DS3_v2
```

### 💡 Performance Tips:

1. **Run during off-peak hours** for better performance
2. **Close unused notebooks** to save memory
3. **Terminate cluster** when not in use
4. **Use Single Node** for learning projects
5. **Monitor costs** in Azure portal

### 📞 Getting Help:

- **Databricks Documentation**: [docs.databricks.com](https://docs.databricks.com)
- **Azure Support**: Available in Azure portal
- **Community Forums**: [community.databricks.com](https://community.databricks.com)
- **Stack Overflow**: Tag questions with `databricks` and `azure`

## ✅ Success Checklist

Before proceeding, ensure:
- [ ] Azure account created and verified
- [ ] Databricks workspace deployed
- [ ] Cluster created and running
- [ ] All 4 notebooks imported
- [ ] Notebooks attached to cluster
- [ ] Ready to execute code!

## 🎉 You're Ready!

Congratulations! Your environment is set up and ready for AI magic. 

**Next step**: Start with Notebook 1 (Data Setup) and follow the step-by-step instructions.

**Remember**: 
- Take your time with each notebook
- Read the explanations to understand what's happening
- Don't worry if you don't understand every detail - you're learning!
- The AI will do most of the heavy lifting for you

**Happy learning and building!** 🚀✨
