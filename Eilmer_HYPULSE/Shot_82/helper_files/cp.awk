# cp.awk
# Scan a history file, picking out pressure and scaling it to compute Cp
# Liam Heffernan, 2024-10-13

BEGIN {}

$1 != "#" {
    t = $1; p = $10; massf_driver = $17; massf_driven = $18; x = $2; y=$3;
    print t*1000.0, p*1e-6, massf_driver, massf_driven, x, y
}

END {}
