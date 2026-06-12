###
#
#
mkdir summary

# HR040
hr=40
for icase in {1..125}; do
	python icp_csk_ctrl_strl.py $hr $icase 
done

# HR060
hr=60
for icase in {126..250}; do
	python icp_csk_ctrl_strl.py $hr $icase 
done

# HR080
hr=80
for icase in {251..375}; do
	python icp_csk_ctrl_strl.py $hr $icase 
done

# HR100
hr=100
for icase in {376..500}; do
	python icp_csk_ctrl_strl.py $hr $icase 
done

# HR120
hr=120
for icase in {501..625}; do
	python icp_csk_ctrl_strl.py $hr $icase 
done
