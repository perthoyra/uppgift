# YKPYT26V2 - Assignment

## Introduction 

I chose to look at the energy consumption of datacenters for this assignment. I wanted to see if it is possible to see
the changes in energy efficiency over time due to the quite rapidly increasing number of datacenters. The question i was
curious about was if the efficiency improving or if it is getting worse.
 
I chose the "Global Data Center & AI Water/Electricity Usage" dataset from [Kraggle](https://www.kaggle.com/datasets/ashyou09/global-data-center-and-ai-waterelectricity-usage/data), this
dataset looked like it contained the data i was looking for. It has the column listed below ( not all of them are used in this exercise). 
The columns i selected was 'Daily_Electricity_Usage_MWh' and 'PUE'


###  Dataset column definitions

| Column name                   | Desctpion
|------------------------------ | ------------------------------
| Year    	                    | Data record year (2019–2025)
| Facility_ID	                | Unique facility identifier
| Facility_Name	                | Data center name
| Owner_Company	                | Facility owner/operator
| City	                        | Facility city
| Country	                    | Facility country
| Facility_Type	                | Hyperscale/AI, Colocation, or Enterprise
| Estimated_Capacity_MW	        | Estimated electrical capacity
| PUE	                        | Power Usage Effectiveness
| Cooling_System_Type	        | Cooling technology category
| WUE_L_per_kWh	                | Water Usage Effectiveness
| Daily_Electricity_Usage_MWh	| Estimated daily electricity consumption
| Daily_Water_Usage_Gallons	    | Estimated daily water consumption
| Surrounding_Water_Stress_Tier	| Regional water stress classification

## Data preparation and implementation

I opted to go with a linear regression model due to the nature of the data, this seemed tobe the best fit 
for the data and the intended purpose.

The dataset does appear not have any missing or duplicate rows but the data preparation still
drops these types of rows if any should exist. Most of the data does seem to be well formed and 
not in need of any transformations. The one exception is the 'Country' column where i saw some
rows which seemed to use japanese or chinese characters, this column is how ever not used.

## Performance and optimizations

This datset doesn't take long to use for training and testing models with, the data seems to be 
well prepared in advance. The size of the data is not huge, it contains 126770 rows and 14 columns in total.
One improvment would be to handle the 'Country' column so it can be used if a analysis of power or water usage
per country ( as an example ) is going to be made.

## Reflections
One of the issues with this data is that it can be pretty hard to know how accurate the base data really is, it is
based on information which might not always be free or easy to get. Energy consupmtion, as an example, at a datacenter
might actually be classified as a business secret since it directly impacts operating cost and the customer costs.