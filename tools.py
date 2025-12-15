
cat_ids = set(['U', 'J', 'Z'])



def validate_code(code):
	if type(code) is not str:
		return False
	elif len(code) != 11:
		return False
	
	owner_code = code[:3]

	if not owner_code.isalpha():
		return False

	category_identifier = code[3]


	if category_identifier not in cat_ids:
		return False


	serial_number = code[4:10]


	if not serial_number.isdigit():
		return False


	chech_digit = code[10]



	if not chech_digit.isdigit():
		return False

	return True


if __name__ == '__main__':

	var = 'CSQU3054383'
	corvar = 'CSQUq054383'
	valid = validate_code(var)

	print(f"is valid: {valid}")